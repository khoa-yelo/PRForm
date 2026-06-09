"""
Fit and apply the PRForm calibration model.

Subcommands
-----------
fit
    Stream per-shard predictions.h5 files, build a subsampled per-nt buffer
    + a per-record buffer, fit five IsotonicRegression objects, save the
    calibrator + metrics + reliability diagrams.

apply
    Apply a saved calibrator to a predictions.h5, emit a sibling
    predictions_calibrated.h5 with per-block sharp + flank tracks and a
    per-record sequence probability table.

Ground-truth labels come straight from target_cls / valid_mask in
predictions.h5 — no join with training_data.csv needed.

Subsample (per-nt)
------------------
    Per block: keep every position where target_cls > 0 ; sample
        max(neg_ratio * n_pos_in_block, 500) negatives uniformly.
    Final downsample: at most neg_ratio * total_positives negatives.
    Mirrors the training/eval policy in train.py / predict.py.
"""

import argparse
import glob
import json
import logging
import os
import sys
from collections import defaultdict

import h5py
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import maximum_filter1d
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, roc_auc_score,
)

from calibrator import PRFormCalibrator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _calibration_curve(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(y_prob, bins[1:-1]), 0, n_bins - 1)
    means = np.full(n_bins, np.nan)
    obs = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        m = bin_ids == b
        counts[b] = int(m.sum())
        if counts[b] > 0:
            means[b] = float(y_prob[m].mean())
            obs[b] = float(y_true[m].mean())
    return means, obs, counts


def _ece(y_true, y_prob, n_bins=10):
    means, obs, counts = _calibration_curve(y_true, y_prob, n_bins)
    n = counts.sum()
    if n == 0:
        return float("nan")
    gap = np.abs(means - obs)
    weights = counts / n
    valid = ~np.isnan(gap)
    return float((weights[valid] * gap[valid]).sum())


def _bytes_to_str(arr):
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in arr]


# ---------------------------------------------------------------------------
# Build training set
# ---------------------------------------------------------------------------

def _taxonomic_weights(rec_keys):
    """Return per-record weights = 1 / count(key) so every taxon contributes equally."""
    from collections import Counter
    counts = Counter(rec_keys)
    return np.array([1.0 / counts[k] for k in rec_keys], dtype=np.float32)


def _read_taxon_keys(meta, n_blocks, level, acc_fallback):
    """Read per-block taxon keys from H5 metadata. level in {'species','genus'}.

    Falls back from {level}_taxid -> {level}_name -> accession_id (no grouping).
    """
    taxid_key = f"{level}_taxid"
    name_key = f"{level}_name"
    if taxid_key in meta:
        return [str(v) for v in meta[taxid_key][:]]
    if name_key in meta:
        return _bytes_to_str(meta[name_key][:])
    return list(acc_fallback)


def build_training_set(shard_dirs, neg_ratio, flank_k, logger,
                        seed=42, chunk_size=100, min_neg_per_block=500,
                        seq_balance_by="none"):
    rng = np.random.default_rng(seed)
    pos_buf = defaultdict(list)
    neg_buf = defaultdict(list)
    record_blocks = defaultdict(list)  # (acc, rec) -> list of (max_prf, has_pos)
    record_taxon = {}                  # (acc, rec) -> taxon key (empty when balance=none)

    win_size = 2 * flank_k + 1
    collect_taxon = seq_balance_by in ("species", "genus")

    for sd in shard_dirs:
        h5_path = os.path.join(sd, "predictions.h5")
        if not os.path.exists(h5_path):
            logger.warning("Missing %s — skipping", h5_path)
            continue
        with h5py.File(h5_path, "r") as f:
            N = f["probs_3"].shape[0]
            acc_all = _bytes_to_str(f["metadata"]["accession_id"][:])
            rec_all = _bytes_to_str(f["metadata"]["record_id"][:])
            taxon_all = (_read_taxon_keys(f["metadata"], N, seq_balance_by, acc_all)
                         if collect_taxon else None)
            logger.info("Shard %s: %d blocks", os.path.basename(sd), N)

            for i_start in range(0, N, chunk_size):
                i_end = min(N, i_start + chunk_size)
                p3 = f["probs_3"][i_start:i_end].astype(np.float32)   # (B, 3, L)
                tc = f["target_cls"][i_start:i_end].astype(np.int8)   # (B, L)
                vm = f["valid_mask"][i_start:i_end].astype(bool)      # (B, L)

                w1 = maximum_filter1d(p3[:, 1], size=win_size, axis=1, mode="nearest")
                w2 = maximum_filter1d(p3[:, 2], size=win_size, axis=1, mode="nearest")
                lbl1 = maximum_filter1d((tc == 1).astype(np.uint8), size=win_size,
                                        axis=1, mode="constant", cval=0) > 0
                lbl2 = maximum_filter1d((tc == 2).astype(np.uint8), size=win_size,
                                        axis=1, mode="constant", cval=0) > 0

                for li in range(i_end - i_start):
                    gi = i_start + li
                    v = vm[li]
                    if not v.any():
                        continue
                    p0v = p3[li, 0][v]
                    p1v = p3[li, 1][v]
                    p2v = p3[li, 2][v]
                    w1v = w1[li][v]
                    w2v = w2[li][v]
                    tcv = tc[li][v]
                    lbl1v = lbl1[li][v].astype(np.uint8)
                    lbl2v = lbl2[li][v].astype(np.uint8)

                    pos_mask = tcv > 0
                    n_pos = int(pos_mask.sum())
                    if n_pos > 0:
                        pos_buf["p0"].append(p0v[pos_mask])
                        pos_buf["p1"].append(p1v[pos_mask])
                        pos_buf["p2"].append(p2v[pos_mask])
                        pos_buf["w1"].append(w1v[pos_mask])
                        pos_buf["w2"].append(w2v[pos_mask])
                        pos_buf["tc"].append(tcv[pos_mask])
                        pos_buf["lbl1"].append(lbl1v[pos_mask])
                        pos_buf["lbl2"].append(lbl2v[pos_mask])

                    neg_idx = np.where(~pos_mask)[0]
                    n_neg_keep = max(neg_ratio * n_pos, min_neg_per_block)
                    n_neg_keep = min(n_neg_keep, len(neg_idx))
                    if n_neg_keep > 0:
                        s = rng.choice(neg_idx, n_neg_keep, replace=False)
                        neg_buf["p0"].append(p0v[s])
                        neg_buf["p1"].append(p1v[s])
                        neg_buf["p2"].append(p2v[s])
                        neg_buf["w1"].append(w1v[s])
                        neg_buf["w2"].append(w2v[s])
                        neg_buf["tc"].append(tcv[s])
                        neg_buf["lbl1"].append(lbl1v[s])
                        neg_buf["lbl2"].append(lbl2v[s])

                    key = (acc_all[gi], rec_all[gi])
                    record_blocks[key].append(
                        (float((p1v + p2v).max()), bool(pos_mask.any()))
                    )
                    if collect_taxon and key not in record_taxon:
                        record_taxon[key] = taxon_all[gi]

        n_pos_so_far = sum(a.size for a in pos_buf.get("p1", []))
        n_neg_so_far = sum(a.size for a in neg_buf.get("p1", []))
        logger.info("  cumulative pos: %d  neg: %d", n_pos_so_far, n_neg_so_far)

    pos_arr = {k: (np.concatenate(v) if v else np.array([], dtype=np.float32))
               for k, v in pos_buf.items()}
    neg_arr = {k: (np.concatenate(v) if v else np.array([], dtype=np.float32))
               for k, v in neg_buf.items()}

    n_pos = pos_arr.get("p1", np.array([])).size
    n_neg = neg_arr.get("p1", np.array([])).size

    if n_pos > 0 and n_neg > neg_ratio * n_pos:
        idx = rng.choice(n_neg, neg_ratio * n_pos, replace=False)
        neg_arr = {k: v[idx] for k, v in neg_arr.items()}
        n_neg = neg_ratio * n_pos
        logger.info("Final downsample to %d negatives (ratio %d)", n_neg, neg_ratio)

    nt = {k: np.concatenate([pos_arr[k], neg_arr[k]]) for k in pos_arr}
    logger.info("Per-nt training set: %d positives, %d negatives", n_pos, n_neg)

    rec_keys = list(record_blocks.keys())
    rec_max = np.asarray(
        [max(b[0] for b in record_blocks[k]) for k in rec_keys], dtype=np.float32,
    )
    rec_lbl = np.asarray(
        [int(any(b[1] for b in record_blocks[k])) for k in rec_keys], dtype=np.int8,
    )
    logger.info("Record-level set: %d records (%d positive)",
                rec_max.size, int(rec_lbl.sum()))

    if collect_taxon:
        rec_taxon = np.asarray([record_taxon[k] for k in rec_keys], dtype=object)
        rec_weights = _taxonomic_weights(rec_taxon.tolist())
        n_taxa = len(set(rec_taxon.tolist()))
        n_pos_taxa = len(set(t for t, lbl in zip(rec_taxon.tolist(), rec_lbl) if lbl))
        logger.info("Balancing iso_seq by %s: %d distinct %s (%d with positive record)",
                    seq_balance_by, n_taxa, seq_balance_by, n_pos_taxa)
    else:
        rec_weights = None

    return nt, rec_max, rec_lbl, rec_weights


# ---------------------------------------------------------------------------
# Fit + evaluate
# ---------------------------------------------------------------------------

def _new_iso():
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)


def fit_calibrator(nt, rec_max, rec_lbl, flank_k, logger, rec_weights=None):
    iso_c0 = _new_iso(); iso_c1 = _new_iso(); iso_c2 = _new_iso()
    iso_m_flank = _new_iso(); iso_p_flank = _new_iso(); iso_seq = _new_iso()

    logger.info("Fit iso_class0 on %d points ...", nt["p0"].size)
    iso_c0.fit(nt["p0"], (nt["tc"] == 0).astype(np.float32))
    logger.info("Fit iso_class1 on %d points ...", nt["p1"].size)
    iso_c1.fit(nt["p1"], (nt["tc"] == 1).astype(np.float32))
    logger.info("Fit iso_class2 on %d points ...", nt["p2"].size)
    iso_c2.fit(nt["p2"], (nt["tc"] == 2).astype(np.float32))
    logger.info("Fit iso_minus1_flank on %d points ...", nt["w1"].size)
    iso_m_flank.fit(nt["w1"], nt["lbl1"].astype(np.float32))
    logger.info("Fit iso_plus1_flank on %d points ...", nt["w2"].size)
    iso_p_flank.fit(nt["w2"], nt["lbl2"].astype(np.float32))
    if rec_weights is None:
        logger.info("Fit iso_seq on %d records (unweighted) ...", rec_max.size)
        iso_seq.fit(rec_max, rec_lbl.astype(np.float32))
    else:
        logger.info("Fit iso_seq on %d records, sum(weights)=%.2f, pos sum(weights)=%.2f ...",
                    rec_max.size, float(rec_weights.sum()),
                    float(rec_weights[rec_lbl > 0].sum()))
        iso_seq.fit(rec_max, rec_lbl.astype(np.float32), sample_weight=rec_weights)

    return PRFormCalibrator(
        iso_class0=iso_c0, iso_class1=iso_c1, iso_class2=iso_c2,
        iso_minus1_flank=iso_m_flank, iso_plus1_flank=iso_p_flank,
        iso_seq=iso_seq, flank_k=flank_k,
    )


def evaluate(calibrator, nt, rec_max, rec_lbl, output_dir, logger, n_bins=10):
    targets = [
        ("class0",       nt["p0"], (nt["tc"] == 0).astype(np.int8), calibrator.iso_class0),
        ("class1",       nt["p1"], (nt["tc"] == 1).astype(np.int8), calibrator.iso_class1),
        ("class2",       nt["p2"], (nt["tc"] == 2).astype(np.int8), calibrator.iso_class2),
        ("minus1_flank", nt["w1"], nt["lbl1"].astype(np.int8),       calibrator.iso_minus1_flank),
        ("plus1_flank",  nt["w2"], nt["lbl2"].astype(np.int8),       calibrator.iso_plus1_flank),
        ("sequence",     rec_max,  rec_lbl,                           calibrator.iso_seq),
    ]
    metrics = {}
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes = axes.ravel()
    for ax, (name, raw, lbl, iso) in zip(axes, targets):
        cal = iso.transform(raw)
        m = {"n": int(lbl.size), "n_pos": int(lbl.sum())}
        m["raw_brier"] = float(brier_score_loss(lbl, raw))
        m["cal_brier"] = float(brier_score_loss(lbl, cal))
        m["raw_ece"] = _ece(lbl, raw, n_bins=n_bins)
        m["cal_ece"] = _ece(lbl, cal, n_bins=n_bins)
        if 0 < lbl.sum() < lbl.size:
            m["raw_pr_auc"] = float(average_precision_score(lbl, raw))
            m["cal_pr_auc"] = float(average_precision_score(lbl, cal))
            m["raw_roc_auc"] = float(roc_auc_score(lbl, raw))
            m["cal_roc_auc"] = float(roc_auc_score(lbl, cal))
        metrics[name] = m

        raw_mean, raw_obs, _ = _calibration_curve(lbl, raw, n_bins=n_bins)
        cal_mean, cal_obs, _ = _calibration_curve(lbl, cal, n_bins=n_bins)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="ideal")
        ax.plot(raw_mean, raw_obs, "o-", label=f"raw  Brier={m['raw_brier']:.3f}")
        ax.plot(cal_mean, cal_obs, "s-", label=f"cal  Brier={m['cal_brier']:.3f}")
        ax.set_xlabel("predicted")
        ax.set_ylabel("observed")
        ax.set_title(f"{name}  (n={m['n']:,}, pos={m['n_pos']:,})")
        ax.legend(loc="upper left", fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    plt.tight_layout()
    fig_path = os.path.join(output_dir, "calibration_curves.png")
    plt.savefig(fig_path, dpi=120)
    plt.close(fig)
    logger.info("Reliability diagrams -> %s", fig_path)
    return metrics


# ---------------------------------------------------------------------------
# Subcommand: fit
# ---------------------------------------------------------------------------

def cmd_fit(args, logger):
    shard_dirs = sorted(glob.glob(os.path.join(args.predictions_root, "*_shard_*")))
    if not shard_dirs:
        logger.error("No shard dirs found under %s", args.predictions_root)
        sys.exit(1)
    logger.info("Found %d shard dirs", len(shard_dirs))

    os.makedirs(args.output_dir, exist_ok=True)

    nt, rec_max, rec_lbl, rec_weights = build_training_set(
        shard_dirs, args.neg_ratio, args.flank_k, logger,
        seed=args.seed, seq_balance_by=args.seq_balance_by,
    )
    calibrator = fit_calibrator(nt, rec_max, rec_lbl, args.flank_k, logger,
                                rec_weights=rec_weights)

    metrics = evaluate(calibrator, nt, rec_max, rec_lbl, args.output_dir, logger)
    metrics["config"] = {
        "neg_ratio": args.neg_ratio,
        "flank_k": args.flank_k,
        "seed": args.seed,
        "n_shards": len(shard_dirs),
        "seq_balance_by": args.seq_balance_by,
    }
    metrics_path = os.path.join(args.output_dir, "calibration_metrics.json")
    with open(metrics_path, "w") as fh:
        json.dump(metrics, fh, indent=2)
    logger.info("Metrics -> %s", metrics_path)

    cal_path = os.path.join(args.output_dir, "calibrator.joblib")
    calibrator.save(cal_path)
    logger.info("Calibrator -> %s", cal_path)

    for name, m in metrics.items():
        if name == "config":
            continue
        if "raw_brier" in m and "cal_brier" in m:
            logger.info(
                "  %-14s  Brier %.4f -> %.4f   ECE %.4f -> %.4f   "
                "PR-AUC %.4f -> %.4f",
                name, m["raw_brier"], m["cal_brier"],
                m["raw_ece"], m["cal_ece"],
                m.get("raw_pr_auc", float("nan")),
                m.get("cal_pr_auc", float("nan")),
            )


# ---------------------------------------------------------------------------
# Subcommand: apply
# ---------------------------------------------------------------------------

def cmd_apply(args, logger):
    calibrator = PRFormCalibrator.load(args.calibrator)
    flank_k = calibrator.flank_k
    logger.info("Loaded calibrator (flank_k=%d) from %s", flank_k, args.calibrator)
    logger.info("Reading predictions from %s", args.predictions)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    with h5py.File(args.predictions, "r") as fin, \
         h5py.File(args.output, "w") as fout:
        N, _, L = fin["probs_3"].shape
        win = 2 * flank_k + 1

        cal_probs_3 = fout.create_dataset(
            "probs_3_calibrated", shape=(N, 3, L), dtype=np.float32, chunks=(1, 3, L),
        )
        cal_minus1 = fout.create_dataset(
            "probs_minus1_flank", shape=(N, L), dtype=np.float32, chunks=(1, L),
        )
        cal_plus1 = fout.create_dataset(
            "probs_plus1_flank", shape=(N, L), dtype=np.float32, chunks=(1, L),
        )

        for k in ["valid_mask", "target_cls", "targets"]:
            if k in fin:
                fout.create_dataset(k, data=fin[k][:])

        if "metadata" in fin:
            mg = fout.create_group("metadata")
            for k in fin["metadata"]:
                mg.create_dataset(k, data=fin["metadata"][k][:])

        chunk_size = 200
        for i_start in range(0, N, chunk_size):
            i_end = min(N, i_start + chunk_size)
            p3 = fin["probs_3"][i_start:i_end].astype(np.float32)  # (B, 3, L)

            c0 = calibrator.iso_class0.transform(p3[:, 0].ravel()).reshape(p3[:, 0].shape)
            c1 = calibrator.iso_class1.transform(p3[:, 1].ravel()).reshape(p3[:, 1].shape)
            c2 = calibrator.iso_class2.transform(p3[:, 2].ravel()).reshape(p3[:, 2].shape)
            s = c0 + c1 + c2
            s = np.where(s == 0, 1.0, s)
            cal_probs_3[i_start:i_end] = np.stack([c0 / s, c1 / s, c2 / s], axis=1).astype(np.float32)

            w1 = maximum_filter1d(p3[:, 1], size=win, axis=1, mode="nearest")
            w2 = maximum_filter1d(p3[:, 2], size=win, axis=1, mode="nearest")
            cal_minus1[i_start:i_end] = (
                calibrator.iso_minus1_flank.transform(w1.ravel())
                .reshape(w1.shape).astype(np.float32)
            )
            cal_plus1[i_start:i_end] = (
                calibrator.iso_plus1_flank.transform(w2.ravel())
                .reshape(w2.shape).astype(np.float32)
            )

            if (i_end // chunk_size) % 20 == 0 or i_end == N:
                logger.info("  per-block calibration: %d / %d", i_end, N)

        # Per-record sequence probability
        acc_all = _bytes_to_str(fin["metadata"]["accession_id"][:])
        rec_all = _bytes_to_str(fin["metadata"]["record_id"][:])
        groups = defaultdict(list)
        for i in range(N):
            groups[(acc_all[i], rec_all[i])].append(i)

        accs, recs, seq_probs, raw_max = [], [], [], []
        for (acc, rec), idx_list in groups.items():
            prf_max = 0.0
            for i in idx_list:
                v = fin["valid_mask"][i].astype(bool)
                if not v.any():
                    continue
                m = float((fin["probs_3"][i, 1][v] + fin["probs_3"][i, 2][v]).max())
                if m > prf_max:
                    prf_max = m
            accs.append(acc)
            recs.append(rec)
            raw_max.append(prf_max)
            seq_probs.append(calibrator.transform_sequence(prf_max))

        rg = fout.create_group("record")
        vlen = h5py.special_dtype(vlen=str)
        rg.create_dataset("accession_id", data=np.array(accs, dtype=object), dtype=vlen)
        rg.create_dataset("record_id",    data=np.array(recs, dtype=object), dtype=vlen)
        rg.create_dataset("raw_max_prf_prob", data=np.asarray(raw_max, dtype=np.float32))
        rg.create_dataset("sequence_prob",    data=np.asarray(seq_probs, dtype=np.float32))
        logger.info("Wrote %d records to %s/record/", len(accs), args.output)

    logger.info("Calibrated h5 -> %s", args.output)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fit = sub.add_parser("fit", help="Fit calibrator from per-shard predictions.h5 files.")
    p_fit.add_argument("--predictions_root", type=str, required=True)
    p_fit.add_argument("--output_dir",       type=str, required=True)
    p_fit.add_argument("--neg_ratio",        type=int, default=1000)
    p_fit.add_argument("--flank_k",          type=int, default=3)
    p_fit.add_argument("--seed",             type=int, default=42)
    p_fit.add_argument(
        "--seq_balance_by", type=str, default="none",
        choices=["none", "species", "genus"],
        help=("Weight iso_seq so each species/genus contributes equally "
              "(weight=1/count). Default 'none' preserves legacy behavior. "
              "Reads {species,genus}_taxid (then _name) from H5 metadata."),
    )

    p_apply = sub.add_parser("apply", help="Apply saved calibrator to a predictions.h5.")
    p_apply.add_argument("--predictions", type=str, required=True)
    p_apply.add_argument("--calibrator",  type=str, required=True)
    p_apply.add_argument("--output",      type=str, required=True)

    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger("calibrate")

    if args.cmd == "fit":
        cmd_fit(args, logger)
    elif args.cmd == "apply":
        cmd_apply(args, logger)


if __name__ == "__main__":
    main()
