"""CLI entry points: `prform predict ...` and `prform download-examples ...`."""

import argparse
import csv
import logging
import os
import shutil
import sys
from importlib.resources import as_file, files

import numpy as np

from prform import __version__
from prform.predictor import PRFormPredictor

CSV_FILENAME = "predictions.csv"
H5_FILENAME = "predictions.h5"


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="prform",
        description="Predict programmed ribosomal frameshift (PRF) sites in RNA sequences.",
    )
    p.add_argument("--version", action="version", version=f"prform {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="<command>")

    pp = sub.add_parser("predict", help="Predict PRF sites in a FASTA file.")
    pp.add_argument("fasta", type=str,
                    help="Input FASTA file (forward strand, ACGT/U; ambiguous bases allowed).")
    pp.add_argument("--outdir", type=str, required=True,
                    help=f"Output directory; writes {CSV_FILENAME} and {H5_FILENAME}.")
    pp.add_argument("--top-k", type=int, default=3,
                    help="Number of top peaks per record to report. Default: 3.")
    pp.add_argument("--checkpoint", type=str, default=None,
                    help="Override the bundled model checkpoint (.pth).")
    pp.add_argument("--calibrator", type=str, default=None,
                    help="Override the bundled calibrator (components dict joblib).")
    pp.add_argument("--device", type=str, default=None,
                    help="'cuda', 'cpu', or e.g. 'cuda:1'. Auto-detect if omitted.")
    pp.add_argument("--batch-size", type=int, default=36)
    pp.add_argument("--quiet", action="store_true",
                    help="Suppress progress logging.")

    dp = sub.add_parser("download-examples",
                        help="Copy the bundled example FASTAs to a directory.")
    dp.add_argument("dest", type=str,
                    help="Destination directory for the example FASTAs.")
    dp.add_argument("--force", action="store_true",
                    help="Overwrite the destination if it already exists.")
    dp.add_argument("--quiet", action="store_true",
                    help="Suppress progress logging.")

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
    fields = ["accession_id", "length", "sequence_prob"]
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
    lengths = np.asarray([r["length"] for r in records], dtype=np.int64)
    acc_ids = [r["accession_id"] for r in records]
    if len(set(acc_ids)) != len(acc_ids):
        raise SystemExit("Duplicate FASTA record IDs are not supported in HDF5 output.")

    with h5py.File(path, "w") as f:
        rg = f.create_group("records")
        vlen = h5py.special_dtype(vlen=str)
        rg.create_dataset("accession_id",
                          data=np.array(acc_ids, dtype=object), dtype=vlen)
        rg.create_dataset("length", data=lengths)
        rg.create_dataset(
            "sequence_prob",
            data=np.asarray([r["sequence_prob"] for r in records], dtype=np.float32),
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

        pg = f.create_group("per_nucleotide")
        for r in records:
            cal = r["cal_probs_3"]
            g = pg.create_group(r["accession_id"])
            g.create_dataset("no_PRF_prob",     data=cal[0].astype(np.float32))
            g.create_dataset("minus1_PRF_prob", data=cal[1].astype(np.float32))
            g.create_dataset("plus1_PRF_prob",  data=cal[2].astype(np.float32))
            g.create_dataset("flank_minus1",    data=r["flank_minus1"].astype(np.float32))
            g.create_dataset("flank_plus1",     data=r["flank_plus1"].astype(np.float32))


def _cmd_predict(args, log):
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

    os.makedirs(args.outdir, exist_ok=True)
    csv_path = os.path.join(args.outdir, CSV_FILENAME)
    h5_path = os.path.join(args.outdir, H5_FILENAME)
    _write_csv(records, csv_path, args.top_k)
    log.info("Wrote summary CSV: %s", csv_path)
    _write_profiles_h5(records, h5_path, args.top_k)
    log.info("Wrote per-nucleotide HDF5: %s", h5_path)


def _cmd_download_examples(args, log):
    dest = os.path.abspath(args.dest)
    if os.path.exists(dest):
        if not args.force:
            raise SystemExit(
                f"{dest} already exists; pass --force to overwrite."
            )
        if os.path.isdir(dest):
            shutil.rmtree(dest)
        else:
            os.remove(dest)

    src_traversable = files("prform") / "_data" / "examples"
    with as_file(src_traversable) as src_path:
        shutil.copytree(src_path, dest)

    n = sum(len(fs) for _, _, fs in os.walk(dest))
    log.info("Copied %d example FASTAs to %s", n, dest)


def main(argv=None):
    args = _parse_args(argv)
    log = _setup_logging(getattr(args, "quiet", False))
    if args.cmd == "predict":
        _cmd_predict(args, log)
    elif args.cmd == "download-examples":
        _cmd_download_examples(args, log)
    else:  # argparse `required=True` should prevent reaching this
        raise SystemExit(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
