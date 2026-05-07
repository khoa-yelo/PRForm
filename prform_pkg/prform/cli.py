"""CLI: `prform input.fasta -o output.csv [--profiles profiles.h5]`."""

import argparse
import csv
import logging
import os
import sys

import numpy as np

from prform import __version__
from prform.predictor import PRFormPredictor


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="prform",
        description="Predict programmed ribosomal frameshift (PRF) sites in RNA sequences.",
    )
    p.add_argument("fasta", type=str,
                   help="Input FASTA file (forward strand, ACGT/U; ambiguous bases allowed).")
    p.add_argument("-o", "--output", type=str, required=True,
                   help="Output CSV path (one row per FASTA record).")
    p.add_argument("--profiles", type=str, default=None,
                   help="Optional output path for an HDF5 file with full per-nucleotide tracks.")
    p.add_argument("--top-k", type=int, default=3,
                   help="Number of top peaks per record to report. Default: 3.")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Override the bundled model checkpoint (.pth).")
    p.add_argument("--calibrator", type=str, default=None,
                   help="Override the bundled calibrator (components dict joblib).")
    p.add_argument("--device", type=str, default=None,
                   help="'cuda', 'cpu', or e.g. 'cuda:1'. Auto-detect if omitted.")
    p.add_argument("--batch-size", type=int, default=36)
    p.add_argument("--quiet", action="store_true",
                   help="Suppress progress logging.")
    p.add_argument("--version", action="version", version=f"prform {__version__}")
    return p.parse_args(argv)


def _setup_logging(quiet):
    logging.basicConfig(
        level=logging.WARNING if quiet else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        stream=sys.stderr,
    )
    return logging.getLogger("prform")


def _write_csv(records, path, top_k):
    if not records:
        raise SystemExit("No records to write — input FASTA produced no usable sequences.")
    fields = [
        "accession_id", "length", "sequence_prob", "raw_max_prf_prob",
    ]
    for k in range(1, top_k + 1):
        fields += [
            f"top{k}_pos", f"top{k}_prob", f"top{k}_type",
            f"top{k}_flank_minus1", f"top{k}_flank_plus1",
        ]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in records:
            row = {
                "accession_id": r["accession_id"],
                "length": r["length"],
                "sequence_prob": r["sequence_prob"],
                "raw_max_prf_prob": r["raw_max_prf_prob"],
            }
            for k in range(1, top_k + 1):
                t = r["top"][k - 1]
                row[f"top{k}_pos"] = t["pos"]
                row[f"top{k}_prob"] = t["prob"]
                row[f"top{k}_type"] = t["type"]
                row[f"top{k}_flank_minus1"] = t["flank_minus1"]
                row[f"top{k}_flank_plus1"] = t["flank_plus1"]
            w.writerow(row)


def _write_profiles_h5(records, path, top_k):
    import h5py
    R = len(records)
    lengths = np.asarray([r["length"] for r in records], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    total_L = int(offsets[-1])

    with h5py.File(path, "w") as f:
        rg = f.create_group("records")
        vlen = h5py.special_dtype(vlen=str)
        rg.create_dataset(
            "accession_id",
            data=np.array([r["accession_id"] for r in records], dtype=object),
            dtype=vlen,
        )
        rg.create_dataset("length", data=lengths)
        rg.create_dataset(
            "sequence_prob",
            data=np.asarray([r["sequence_prob"] for r in records], dtype=np.float32),
        )
        rg.create_dataset(
            "raw_max_prf_prob",
            data=np.asarray([r["raw_max_prf_prob"] for r in records], dtype=np.float32),
        )
        for k in range(1, top_k + 1):
            for key, dtype in [
                ("pos", np.int64), ("prob", np.float32), ("type", np.int8),
                ("flank_minus1", np.float32), ("flank_plus1", np.float32),
            ]:
                rg.create_dataset(
                    f"top{k}_{key}",
                    data=np.asarray(
                        [r["top"][k - 1][key] for r in records], dtype=dtype,
                    ),
                )

        pg = f.create_group("profiles")
        pg.create_dataset("flat_offset", data=offsets)
        raw_3 = pg.create_dataset("raw_probs_3", shape=(3, total_L), dtype=np.float32)
        cal_3 = pg.create_dataset("cal_probs_3", shape=(3, total_L), dtype=np.float32)
        fm1   = pg.create_dataset("flank_minus1", shape=(total_L,), dtype=np.float32)
        fp1   = pg.create_dataset("flank_plus1",  shape=(total_L,), dtype=np.float32)
        for i, r in enumerate(records):
            s, e = int(offsets[i]), int(offsets[i + 1])
            raw_3[:, s:e] = r["raw_probs_3"]
            cal_3[:, s:e] = r["cal_probs_3"]
            fm1[s:e]      = r["flank_minus1"]
            fp1[s:e]      = r["flank_plus1"]


def main(argv=None):
    args = _parse_args(argv)
    log = _setup_logging(args.quiet)

    log.info("prform %s", __version__)
    log.info("Loading model + calibrator ...")
    predictor = PRFormPredictor(
        checkpoint=args.checkpoint,
        calibrator=args.calibrator,
        device=args.device,
        batch_size=args.batch_size,
    )
    log.info("Device: %s", predictor.device)

    log.info("Reading FASTA: %s", args.fasta)
    records = predictor.predict_fasta(args.fasta, top_k=args.top_k)
    log.info("Predicted on %d records", len(records))

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    _write_csv(records, args.output, args.top_k)
    log.info("Wrote summary CSV: %s", args.output)

    if args.profiles:
        os.makedirs(os.path.dirname(args.profiles) or ".", exist_ok=True)
        _write_profiles_h5(records, args.profiles, args.top_k)
        log.info("Wrote profiles HDF5: %s", args.profiles)


if __name__ == "__main__":
    main()
