"""
PRForm production prediction.

Pipeline
--------
FASTA -> blocks (SpliceAI-style flanked windows) -> PRForm checkpoint
       -> raw 3-class probabilities -> PRFormCalibrator -> calibrated
          per-nucleotide tracks + record-level probability.

Inputs
------
    --fasta        FASTA of sequences to score (one record per sequence).
    --checkpoint   Trained PRForm checkpoint (e.g. model_best.pth).
    --calibrator   Saved PRFormCalibrator (.joblib).
    --output_dir   Where to write predictions.

Outputs (in --output_dir)
-------------------------
predictions.h5
    /records/accession_id        (R,)  str   sequence id from FASTA header
    /records/length              (R,)  int   real sequence length (post-strip)
    /records/sequence_prob       (R,)  f32   P(record contains a PRF site); with
                                             --both-strands this is the per-record
                                             max over forward/reverse strands
    /records/strand              (R,)  str   winning strand ('+' or '-'); always
                                             '+' without --both-strands
    /records/sequence_prob_fwd   (R,)  f32   forward-strand sequence_prob
    /records/sequence_prob_rev   (R,)  f32   reverse-strand sequence_prob (NaN
                                             without --both-strands)
    /records/raw_max_prf_prob    (R,)  f32   raw model max(p(-1)+p(+1))
    /records/top{1,2,3}_pos      (R,)  int   1-based pos of top peak (calibrated PRF prob)
    /records/top{1,2,3}_prob     (R,)  f32   calibrated PRF prob at peak
    /records/top{1,2,3}_type     (R,)  i8    predicted type (-1, 0, +1)
    /records/top{1,2,3}_flank_minus1   (R,) f32   flank-track at peak (-1 PRF)
    /records/top{1,2,3}_flank_plus1    (R,) f32   flank-track at peak (+1 PRF)
    /profiles/flat_offset        (R+1,) i64  start indices into flat arrays
    /profiles/raw_probs_3        (3, total_L) f32   raw model probs, no padding
    /profiles/cal_probs_3        (3, total_L) f32   sharp calibrated, renormalized
    /profiles/flank_minus1       (total_L,)   f32   -1 PRF flank track
    /profiles/flank_plus1        (total_L,)   f32   +1 PRF flank track

predictions_summary.csv
    One row per record. Same metadata + top-k columns as /records/, no profile arrays.

Calibrator is applied per-block (matches the per-block windowed-max used to fit
it) and tracks are then concatenated per record, with valid_mask used to drop
right-padding before any aggregation.

Usage
-----
python predict_production.py \\
    --fasta sequences.fasta \\
    --checkpoint /.../output_spliceai/model_best.pth \\
    --calibrator /.../output_spliceai/calibrator/calibrator.joblib \\
    --output_dir results/
"""

import argparse
import logging
import os
import sys
from collections import defaultdict

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from calibrator import PRFormCalibrator
from predict import (
    _InMemoryDataset, _load_model, _parse_fasta, _run_inference,
    _sequence_to_blocks,
)


_TYPE_LABEL = {0: 0, 1: -1, 2: 1}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--fasta",       type=str, required=True)
    p.add_argument("--checkpoint",  type=str, required=True)
    p.add_argument("--calibrator",  type=str, required=True)
    p.add_argument("--output_dir",  type=str, required=True)
    p.add_argument("--arch",        type=str, default="spliceai",
                   choices=["spliceai", "convnext"])
    p.add_argument("--flank",        type=int,   default=5000)
    p.add_argument("--block_len",    type=int,   default=15000)
    p.add_argument("--batch_size",   type=int,   default=36)
    p.add_argument("--mid_channels", type=int,   default=32)
    p.add_argument("--dropout",      type=float, default=0.4)
    p.add_argument("--top_k",        type=int,   default=3)
    p.add_argument("--num_workers",  type=int,   default=1)
    p.add_argument("--both-strands", dest="both_strands", action="store_true",
                   help="Score each record on the forward strand AND its "
                        "reverse complement, then report the higher-scoring "
                        "strand per record. PRForm is a directional detector, "
                        "so a PRF encoded on the minus strand of the input is "
                        "only seen on the reverse-complement pass.")
    return p.parse_args()


def _find_top_k(prf_prob, type_arr, k):
    n = min(k, prf_prob.size)
    if n == 0:
        return [{"pos": -1, "prob": float("nan"), "type": 0}] * k
    top_idx = np.argsort(prf_prob)[-n:][::-1]
    out = [
        {"pos": int(i) + 1,
         "prob": float(prf_prob[i]),
         "type": int(type_arr[i])}
        for i in top_idx
    ]
    while len(out) < k:
        out.append({"pos": -1, "prob": float("nan"), "type": 0})
    return out


def _compute_peaks(cal, fm1, fp1, top_k):
    """Top-k calibrated PRF peaks + their flank-track values, from per-nt tracks."""
    prf_prob = cal[1] + cal[2]
    pred_cls = cal.argmax(axis=0)
    type_arr = np.array([_TYPE_LABEL[int(c)] for c in pred_cls], dtype=np.int8)
    top = _find_top_k(prf_prob, type_arr, k=top_k)
    for t in top:
        if 0 < t["pos"] <= fm1.size:
            t["flank_minus1"] = float(fm1[t["pos"] - 1])
            t["flank_plus1"] = float(fp1[t["pos"] - 1])
        else:
            t["flank_minus1"] = float("nan")
            t["flank_plus1"] = float("nan")
    return top


def calibrate_per_block(probs_3, calibrator, logger):
    """Apply calibrator.predict to every block; return parallel lists."""
    N = probs_3.shape[0]
    cal_b, fm1_b, fp1_b = [], [], []
    for i in range(N):
        out = calibrator.predict(probs_3[i])
        cal_b.append(out["probs_3"])
        fm1_b.append(out["probs_minus1_flank"])
        fp1_b.append(out["probs_plus1_flank"])
        if (i + 1) % 1000 == 0 or i + 1 == N:
            logger.info("  per-block calibration: %d / %d", i + 1, N)
    return cal_b, fm1_b, fp1_b


def aggregate_records(probs_3, valid_mask, meta,
                       cal_blocks, fm1_blocks, fp1_blocks,
                       calibrator, top_k, logger):
    """Concatenate blocks per record, strip padding, compute peaks + seq prob."""
    N = probs_3.shape[0]
    acc_ids = meta.get("accession_id", [""] * N)
    rec_ids = meta.get("record_id", [""] * N)
    blk_idxs = meta.get("block_idx", [0] * N)

    groups = defaultdict(list)
    for i in range(N):
        groups[(str(acc_ids[i]), str(rec_ids[i]))].append(i)

    records_data = []
    for (acc, rec), idx_list in groups.items():
        order = sorted(idx_list, key=lambda i: blk_idxs[i])
        raw_full = np.concatenate([probs_3[i] for i in order], axis=1)         # (3, sum_L)
        cal_full = np.concatenate([cal_blocks[i] for i in order], axis=1)
        fm1_full = np.concatenate([fm1_blocks[i] for i in order])
        fp1_full = np.concatenate([fp1_blocks[i] for i in order])
        v_full = np.concatenate([valid_mask[i] for i in order]).astype(bool)
        if not v_full.any():
            logger.warning("Record (%s, %s) has no valid positions — skipping.", acc, rec)
            continue

        raw = raw_full[:, v_full].astype(np.float32)
        cal = cal_full[:, v_full].astype(np.float32)
        fm1 = fm1_full[v_full].astype(np.float32)
        fp1 = fp1_full[v_full].astype(np.float32)

        top = _compute_peaks(cal, fm1, fp1, top_k)

        raw_max = float((raw[1] + raw[2]).max())
        seq_prob = calibrator.transform_sequence(raw_max)

        records_data.append({
            "accession_id": acc,
            "record_id": rec,
            "length": int(raw.shape[1]),
            "raw_probs_3": raw,
            "cal_probs_3": cal,
            "flank_minus1": fm1,
            "flank_plus1": fp1,
            "sequence_prob": float(seq_prob),
            "raw_max_prf_prob": raw_max,
            "top": top,
        })
    logger.info("Aggregated %d records.", len(records_data))
    return records_data


def write_outputs(records_data, output_dir, top_k, logger):
    if not records_data:
        logger.error("No records to write — aborting.")
        return

    h5_path = os.path.join(output_dir, "predictions.h5")
    csv_path = os.path.join(output_dir, "predictions_summary.csv")

    R = len(records_data)
    lengths = np.asarray([r["length"] for r in records_data], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    total_L = int(offsets[-1])

    logger.info("Writing %d records (total nucleotides = %d) -> %s",
                R, total_L, h5_path)

    with h5py.File(h5_path, "w") as fout:
        rg = fout.create_group("records")
        vlen = h5py.special_dtype(vlen=str)
        rg.create_dataset(
            "accession_id",
            data=np.array([r["accession_id"] for r in records_data], dtype=object),
            dtype=vlen,
        )
        rg.create_dataset(
            "record_id",
            data=np.array([r["record_id"] for r in records_data], dtype=object),
            dtype=vlen,
        )
        rg.create_dataset("length", data=lengths)
        rg.create_dataset(
            "sequence_prob",
            data=np.asarray([r["sequence_prob"] for r in records_data], dtype=np.float32),
        )
        rg.create_dataset(
            "strand",
            data=np.array([r.get("strand", "+") for r in records_data], dtype=object),
            dtype=vlen,
        )
        rg.create_dataset(
            "sequence_prob_fwd",
            data=np.asarray([r.get("sequence_prob_fwd", np.nan) for r in records_data],
                            dtype=np.float32),
        )
        rg.create_dataset(
            "sequence_prob_rev",
            data=np.asarray([r.get("sequence_prob_rev", np.nan) for r in records_data],
                            dtype=np.float32),
        )
        rg.create_dataset(
            "raw_max_prf_prob",
            data=np.asarray([r["raw_max_prf_prob"] for r in records_data], dtype=np.float32),
        )
        for k in range(1, top_k + 1):
            rg.create_dataset(
                f"top{k}_pos",
                data=np.asarray([r["top"][k - 1]["pos"] for r in records_data], dtype=np.int64),
            )
            rg.create_dataset(
                f"top{k}_prob",
                data=np.asarray([r["top"][k - 1]["prob"] for r in records_data], dtype=np.float32),
            )
            rg.create_dataset(
                f"top{k}_type",
                data=np.asarray([r["top"][k - 1]["type"] for r in records_data], dtype=np.int8),
            )
            rg.create_dataset(
                f"top{k}_flank_minus1",
                data=np.asarray([r["top"][k - 1]["flank_minus1"] for r in records_data], dtype=np.float32),
            )
            rg.create_dataset(
                f"top{k}_flank_plus1",
                data=np.asarray([r["top"][k - 1]["flank_plus1"] for r in records_data], dtype=np.float32),
            )

        pg = fout.create_group("profiles")
        pg.create_dataset("flat_offset", data=offsets)
        raw_3 = pg.create_dataset("raw_probs_3", shape=(3, total_L), dtype=np.float32)
        cal_3 = pg.create_dataset("cal_probs_3", shape=(3, total_L), dtype=np.float32)
        fm1   = pg.create_dataset("flank_minus1", shape=(total_L,), dtype=np.float32)
        fp1   = pg.create_dataset("flank_plus1",  shape=(total_L,), dtype=np.float32)
        for i, r in enumerate(records_data):
            s, e = int(offsets[i]), int(offsets[i + 1])
            raw_3[:, s:e] = r["raw_probs_3"]
            cal_3[:, s:e] = r["cal_probs_3"]
            fm1[s:e]      = r["flank_minus1"]
            fp1[s:e]      = r["flank_plus1"]

    rows = []
    for r in records_data:
        row = {
            "accession_id": r["accession_id"],
            "record_id": r["record_id"],
            "length": r["length"],
            "sequence_prob": r["sequence_prob"],
            "strand": r.get("strand", "+"),
            "sequence_prob_fwd": r.get("sequence_prob_fwd", float("nan")),
            "sequence_prob_rev": r.get("sequence_prob_rev", float("nan")),
            "raw_max_prf_prob": r["raw_max_prf_prob"],
        }
        for k in range(1, top_k + 1):
            t = r["top"][k - 1]
            row[f"top{k}_pos"] = t["pos"]
            row[f"top{k}_prob"] = t["prob"]
            row[f"top{k}_type"] = t["type"]
            row[f"top{k}_flank_minus1"] = t["flank_minus1"]
            row[f"top{k}_flank_plus1"]  = t["flank_plus1"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    logger.info("Wrote %s", csv_path)


def build_blocks(fasta, strand, block_len, flank, logger):
    """Build blocks for one strand. strand='-' reverse-complements each record
    (same canonicalization create_datasets.py applies to minus-strand records)."""
    blocks = []
    for seq_id, sequence in _parse_fasta(fasta):
        blocks.extend(_sequence_to_blocks(
            seq_id=seq_id, sequence=sequence, strand=strand,
            prf_positions_1b=[], prf_types=[],
            block_len=block_len, flank=flank, extra_meta={},
        ))
    logger.info("Built %d blocks for strand '%s'", len(blocks), strand)
    return blocks


def score_blocks(blocks, model, device, calibrator, args, logger):
    """Run inference + per-block calibration + record aggregation for one strand."""
    dataset = _InMemoryDataset(blocks)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
    )
    probs_3, _, valid_mask, meta = _run_inference(model, loader, device, logger)
    cal_b, fm1_b, fp1_b = calibrate_per_block(probs_3, calibrator, logger)
    return aggregate_records(
        probs_3, valid_mask, meta, cal_b, fm1_b, fp1_b,
        calibrator, args.top_k, logger,
    )


def _flip_to_forward(rec, top_k):
    """Reverse a minus-strand record's per-nt tracks back to forward-genome
    coordinate order so positions/profiles align with the input orientation.
    Class channels are unchanged (a -1 PRF read on the minus strand is still
    -1); only position order is mirrored. Peaks are recomputed afterward."""
    rec["raw_probs_3"] = rec["raw_probs_3"][:, ::-1].copy()
    rec["cal_probs_3"] = rec["cal_probs_3"][:, ::-1].copy()
    rec["flank_minus1"] = rec["flank_minus1"][::-1].copy()
    rec["flank_plus1"] = rec["flank_plus1"][::-1].copy()
    rec["top"] = _compute_peaks(
        rec["cal_probs_3"], rec["flank_minus1"], rec["flank_plus1"], top_k)
    return rec


def merge_strands(fwd_records, rev_records, top_k, logger):
    """Per record, keep the higher-scoring strand. Adds strand /
    sequence_prob_fwd / sequence_prob_rev fields. Minus-strand winners are
    flipped back to forward-genome coordinates."""
    rev_by_key = {(r["accession_id"], r["record_id"]): r for r in rev_records}
    out = []
    n_rev_wins = 0
    for f in fwd_records:
        key = (f["accession_id"], f["record_id"])
        r = rev_by_key.pop(key, None)
        f_prob = f["sequence_prob"]
        if r is not None and r["sequence_prob"] > f_prob:
            r = _flip_to_forward(r, top_k)
            r["strand"] = "-"
            r["sequence_prob_fwd"] = f_prob
            r["sequence_prob_rev"] = r["sequence_prob"]
            out.append(r)
            n_rev_wins += 1
        else:
            f["strand"] = "+"
            f["sequence_prob_fwd"] = f_prob
            f["sequence_prob_rev"] = (r["sequence_prob"] if r is not None
                                      else float("nan"))
            out.append(f)
    # Defensive: records present only on the reverse pass.
    for r in rev_by_key.values():
        r = _flip_to_forward(r, top_k)
        r["strand"] = "-"
        r["sequence_prob_fwd"] = float("nan")
        r["sequence_prob_rev"] = r["sequence_prob"]
        out.append(r)
    logger.info("Both-strands merge: %d records, reverse strand won for %d",
                len(out), n_rev_wins)
    return out


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            logging.FileHandler(os.path.join(args.output_dir, "predict_production.log")),
            logging.StreamHandler(sys.stdout),
        ],
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger("predict_production")

    logger.info("FASTA: %s", args.fasta)
    fwd_blocks = build_blocks(args.fasta, "+", args.block_len, args.flank, logger)
    if not fwd_blocks:
        logger.error("No blocks produced from %s — aborting.", args.fasta)
        sys.exit(1)
    logger.info("block_len=%d, flank=%d, both_strands=%s",
                args.block_len, args.flank, args.both_strands)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)
    model = _load_model(
        args.checkpoint, args.arch, args.flank,
        in_channels=_InMemoryDataset(fwd_blocks).in_channels,
        mid_channels=args.mid_channels, dropout=args.dropout, device=device,
    )
    logger.info("Loaded %s from %s", model.__class__.__name__, args.checkpoint)

    logger.info("Loading calibrator: %s", args.calibrator)
    calibrator = PRFormCalibrator.load(args.calibrator)
    logger.info("Calibrator: %r", calibrator)

    logger.info("Scoring forward strand ...")
    fwd_records = score_blocks(fwd_blocks, model, device, calibrator, args, logger)

    if args.both_strands:
        logger.info("Scoring reverse-complement strand ...")
        rev_blocks = build_blocks(args.fasta, "-", args.block_len, args.flank, logger)
        rev_records = score_blocks(rev_blocks, model, device, calibrator, args, logger)
        records_data = merge_strands(fwd_records, rev_records, args.top_k, logger)
    else:
        for r in fwd_records:
            r["strand"] = "+"
            r["sequence_prob_fwd"] = r["sequence_prob"]
            r["sequence_prob_rev"] = float("nan")
        records_data = fwd_records

    write_outputs(records_data, args.output_dir, args.top_k, logger)
    logger.info("Done. Output -> %s", args.output_dir)


if __name__ == "__main__":
    main()
