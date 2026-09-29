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
from prform.predictor import (
    DEFAULT_MODEL,
    MODEL_NAMES,
    PRFormPredictor,
    available_models,
)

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
    pp.add_argument("--model", type=str, default=DEFAULT_MODEL,
                    choices=list(MODEL_NAMES),
                    help="Which bundled model to use — "
                         + "; ".join(f"{k}: {v}" for k, v in available_models().items())
                         + ". Output format is identical for every model. "
                           f"Default: {DEFAULT_MODEL}.")
    pp.add_argument("--checkpoint", type=str, default=None,
                    help="Override the bundled model checkpoint (.pth). Must "
                         "match the architecture selected by --model.")
    pp.add_argument("--calibrator", type=str, default=None,
                    help="Override the calibrator bundled with --model "
                         "(components dict joblib). Calibration is specific "
                         "to the checkpoint it was fit on, so override this "
                         "only together with --checkpoint.")
    pp.add_argument("--device", type=str, default=None,
                    help="'cuda', 'cpu', or e.g. 'cuda:1'. Auto-detect if omitted.")
    pp.add_argument("--batch-size", type=int, default=36,
                    help="Internal model batch size over flanked blocks. Default: 36.")
    pp.add_argument("--chunk-size", type=int, default=32,
                    help="FASTA records per streaming chunk. Each chunk is "
                         "predicted, written to disk, and discarded — bounding "
                         "RAM use on large FASTAs. Default: 32.")
    pp.add_argument("--both-strands", dest="both_strands", action="store_true",
                    help="Score each record on the forward strand AND its "
                         "reverse complement. PRForm is a directional detector, "
                         "so a PRF encoded on the minus strand of the input is "
                         "only seen on the reverse-complement pass. Both "
                         "orientations are reported (fwd_/rev_ columns and "
                         "fwd/rev per-nucleotide subgroups), both in "
                         "forward-genome coordinates. Doubles runtime.")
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
    ("pos", np.int64),
    ("minus1_PRF_prob", np.float32),
    ("plus1_PRF_prob", np.float32),
    ("type", np.int8),
]
_MISSING_PEAK = {"pos": -1, "minus1_PRF_prob": float("nan"),
                 "plus1_PRF_prob": float("nan"), "type": 0}


def _strand_prefixes(both_strands):
    """With --both-strands each orientation gets its own column/dataset block;
    otherwise the single (winning = forward) block is unprefixed."""
    return ("fwd_", "rev_") if both_strands else ("",)


def _top_fields(top_k, both_strands):
    """[(field_name, dtype), ...] for the per-peak scalars."""
    out = []
    for prefix in _strand_prefixes(both_strands):
        for k in range(1, top_k + 1):
            for key, dtype in _TOP_SCALAR_DTYPES:
                out.append((f"{prefix}top{k}_{key}", dtype))
    return out


def _csv_fields(top_k, both_strands):
    return (["accession_id", "length"]
            + [name for name, _ in _top_fields(top_k, both_strands)])


def _peaks_for(rec, prefix, top_k):
    """Peak list for one column block; NaN-filled if that strand is missing."""
    if not prefix:
        return rec["top"]
    view = rec["fwd"] if prefix == "fwd_" else rec["rev"]
    if view is None:
        return [dict(_MISSING_PEAK)] * top_k
    return view["top"]


def _csv_row(rec, top_k, both_strands):
    row = {"accession_id": rec["accession_id"],
           "length": rec["length"]}
    for prefix in _strand_prefixes(both_strands):
        top = _peaks_for(rec, prefix, top_k)
        for k in range(1, top_k + 1):
            t = top[k - 1]
            for key, _ in _TOP_SCALAR_DTYPES:
                row[f"{prefix}top{k}_{key}"] = t[key]
    return row


_TRACK_NAMES = ("no_PRF_prob", "minus1_PRF_prob", "plus1_PRF_prob")


def _write_tracks(g, src):
    """Copy the per-nucleotide tracks out of a record (or a fwd/rev view)."""
    for name in _TRACK_NAMES:
        g.create_dataset(name, data=src[name].astype(np.float32))


def _write_record_per_nucleotide(pg, rec, both_strands):
    """Without --both-strands: one flat group of tracks per record. With it:
    "fwd" and "rev" subgroups, both already in forward-genome coordinates."""
    g = pg.create_group(rec["accession_id"])
    if not both_strands:
        _write_tracks(g, rec)
        return
    for name, view in (("fwd", rec["fwd"]), ("rev", rec["rev"])):
        if view is not None:
            _write_tracks(g.create_group(name), view)


def _write_records_group(h5f, summary, top_k, both_strands):
    import h5py
    rg = h5f.create_group("records")
    vlen = h5py.special_dtype(vlen=str)
    rg.create_dataset("accession_id",
                      data=np.array(summary["accession_id"], dtype=object),
                      dtype=vlen)
    rg.create_dataset("length",
                      data=np.asarray(summary["length"], dtype=np.int64))
    for name, dtype in _top_fields(top_k, both_strands):
        rg.create_dataset(name, data=np.asarray(summary[name], dtype=dtype))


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
    log.info("Loading model %r + calibrator ...", args.model)
    predictor = PRFormPredictor(
        model=args.model,
        checkpoint=args.checkpoint,
        calibrator=args.calibrator,
        device=args.device,
        batch_size=args.batch_size,
    )
    log.info("Model: %s (%s); context %d nt (flank +/-%d)",
             predictor.model_name,
             available_models()[predictor.model_name],
             2 * predictor.flank + 1, predictor.flank)
    log.info("Device: %s", predictor.device)

    os.makedirs(args.outdir, exist_ok=True)
    csv_path = os.path.join(args.outdir, CSV_FILENAME)
    h5_path = os.path.join(args.outdir, H5_FILENAME)

    fields = _csv_fields(args.top_k, args.both_strands)
    summary = {f: [] for f in fields}
    seen_ids = set()
    t0 = time.time()

    if args.both_strands:
        log.info("Both-strands mode: scoring forward + reverse complement.")
    log.info("Streaming FASTA: %s (chunk_size=%d)", args.fasta, args.chunk_size)
    n_rev_wins = 0
    with open(csv_path, "w", newline="") as csv_fh, \
            h5py.File(h5_path, "w") as h5f:
        writer = csv.DictWriter(csv_fh, fieldnames=fields)
        writer.writeheader()
        pg = None if args.no_per_nucleotide else h5f.create_group("per_nucleotide")

        for chunk in _chunked(parse_fasta(args.fasta), args.chunk_size):
            results = predictor.predict_sequences(
                chunk, top_k=args.top_k, both_strands=args.both_strands)
            for rec in results:
                acc = rec["accession_id"]
                if rec["strand"] == "-":
                    n_rev_wins += 1
                if acc in seen_ids:
                    raise SystemExit(
                        f"Duplicate record_id {acc!r} — HDF5 schema requires "
                        f"unique IDs."
                    )
                seen_ids.add(acc)

                row = _csv_row(rec, args.top_k, args.both_strands)
                writer.writerow(row)
                for f in fields:
                    summary[f].append(row[f])
                if pg is not None:
                    _write_record_per_nucleotide(pg, rec, args.both_strands)
            csv_fh.flush()

            elapsed = time.time() - t0
            rate = len(seen_ids) / elapsed if elapsed > 0 else 0
            log.info("  predicted %s records (%.1f rec/s, %.1f min)",
                     f"{len(seen_ids):,}", rate, elapsed / 60)

        if not seen_ids:
            raise SystemExit("No records to write — input FASTA produced no usable sequences.")
        _write_records_group(h5f, summary, args.top_k, args.both_strands)

    if args.both_strands:
        log.info("Reverse strand won for %d of %d records.",
                 n_rev_wins, len(seen_ids))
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
    log.info("Copied %d example files to %s", n, dest)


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
