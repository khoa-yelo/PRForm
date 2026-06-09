"""CLI entry points: `prform predict ...` and `prform download-examples ...`."""

import argparse
import csv
import logging
import os
import shutil
import sys
import time
from importlib.resources import as_file, files
from itertools import islice

import numpy as np

from prform import __version__
from prform._io import parse_fasta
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
    pp.add_argument("--batch-size", type=int, default=36,
                    help="Internal model batch size over flanked blocks. Default: 36.")
    pp.add_argument("--chunk-size", type=int, default=32,
                    help="FASTA records per streaming chunk. Each chunk is "
                         "predicted, written to disk, and discarded — bounding "
                         "RAM use on large FASTAs. Default: 32.")
    pp.add_argument("--no-per-nucleotide", action="store_true",
                    help="Skip writing the per_nucleotide group in "
                         f"{H5_FILENAME}; only the small records summary is "
                         "kept. Use this for large FASTAs where the per-base "
                         "tracks would dominate disk usage.")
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


_TOP_SCALAR_DTYPES = [
    ("pos", np.int64), ("prob", np.float32), ("type", np.int8),
    ("flank_minus1", np.float32), ("flank_plus1", np.float32),
]


def _csv_fields(top_k):
    fields = ["accession_id", "length", "sequence_prob"]
    for k in range(1, top_k + 1):
        fields += [f"top{k}_pos", f"top{k}_prob", f"top{k}_type",
                   f"top{k}_flank_minus1", f"top{k}_flank_plus1"]
    return fields


def _csv_row(rec, top_k):
    row = {"accession_id": rec["accession_id"],
           "length": rec["length"],
           "sequence_prob": rec["sequence_prob"]}
    for k in range(1, top_k + 1):
        t = rec["top"][k - 1]
        row[f"top{k}_pos"] = t["pos"]
        row[f"top{k}_prob"] = t["prob"]
        row[f"top{k}_type"] = t["type"]
        row[f"top{k}_flank_minus1"] = t["flank_minus1"]
        row[f"top{k}_flank_plus1"] = t["flank_plus1"]
    return row


def _write_record_per_nucleotide(pg, rec):
    cal = rec["cal_probs_3"]
    g = pg.create_group(rec["accession_id"])
    g.create_dataset("no_PRF_prob",     data=cal[0].astype(np.float32))
    g.create_dataset("minus1_PRF_prob", data=cal[1].astype(np.float32))
    g.create_dataset("plus1_PRF_prob",  data=cal[2].astype(np.float32))
    g.create_dataset("flank_minus1",    data=rec["flank_minus1"].astype(np.float32))
    g.create_dataset("flank_plus1",     data=rec["flank_plus1"].astype(np.float32))


def _write_records_group(h5f, summary, top_k):
    import h5py
    rg = h5f.create_group("records")
    vlen = h5py.special_dtype(vlen=str)
    rg.create_dataset("accession_id",
                      data=np.array(summary["accession_id"], dtype=object),
                      dtype=vlen)
    rg.create_dataset("length",
                      data=np.asarray(summary["length"], dtype=np.int64))
    rg.create_dataset("sequence_prob",
                      data=np.asarray(summary["sequence_prob"], dtype=np.float32))
    for k in range(1, top_k + 1):
        for key, dtype in _TOP_SCALAR_DTYPES:
            rg.create_dataset(f"top{k}_{key}",
                              data=np.asarray(summary[f"top{k}_{key}"], dtype=dtype))


def _chunked(iterable, size):
    it = iter(iterable)
    while True:
        chunk = list(islice(it, size))
        if not chunk:
            return
        yield chunk


def _cmd_predict(args, log):
    import h5py

    log.info("prform %s", __version__)
    log.info("Loading model + calibrator ...")
    predictor = PRFormPredictor(
        checkpoint=args.checkpoint,
        calibrator=args.calibrator,
        device=args.device,
        batch_size=args.batch_size,
    )
    log.info("Device: %s", predictor.device)

    os.makedirs(args.outdir, exist_ok=True)
    csv_path = os.path.join(args.outdir, CSV_FILENAME)
    h5_path = os.path.join(args.outdir, H5_FILENAME)

    fields = _csv_fields(args.top_k)
    summary = {f: [] for f in fields}
    seen_ids = set()
    t0 = time.time()

    log.info("Streaming FASTA: %s (chunk_size=%d)", args.fasta, args.chunk_size)
    with open(csv_path, "w", newline="") as csv_fh, \
            h5py.File(h5_path, "w") as h5f:
        writer = csv.DictWriter(csv_fh, fieldnames=fields)
        writer.writeheader()
        pg = None if args.no_per_nucleotide else h5f.create_group("per_nucleotide")

        for chunk in _chunked(parse_fasta(args.fasta), args.chunk_size):
            results = predictor.predict_sequences(chunk, top_k=args.top_k)
            for rec in results:
                acc = rec["accession_id"]
                if acc in seen_ids:
                    raise SystemExit(
                        f"Duplicate record_id {acc!r} — HDF5 schema requires "
                        f"unique IDs."
                    )
                seen_ids.add(acc)

                row = _csv_row(rec, args.top_k)
                writer.writerow(row)
                for f in fields:
                    summary[f].append(row[f])
                if pg is not None:
                    _write_record_per_nucleotide(pg, rec)
            csv_fh.flush()

            elapsed = time.time() - t0
            rate = len(seen_ids) / elapsed if elapsed > 0 else 0
            log.info("  predicted %s records (%.1f rec/s, %.1f min)",
                     f"{len(seen_ids):,}", rate, elapsed / 60)

        if not seen_ids:
            raise SystemExit("No records to write — input FASTA produced no usable sequences.")
        _write_records_group(h5f, summary, args.top_k)

    log.info("Wrote summary CSV: %s", csv_path)
    if args.no_per_nucleotide:
        log.info("Wrote summary HDF5 (no per_nucleotide): %s", h5_path)
    else:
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
