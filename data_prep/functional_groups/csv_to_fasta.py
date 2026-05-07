#!/usr/bin/env python
"""Export protein CSVs to a combined protein FASTA.

Two schemas supported:
  flat       single protein per row: protein_sequence/protein_id/protein_name
  multi_pos  up to three candidates per row: {k}_pos_protein_sequences/_id/_name for k=1,2,3

FASTA IDs are source-tagged to avoid collisions when clustering jointly:
  flat       <tag>_rec{record_id}_row{row_idx}
  multi_pos  <tag>_rec{record_id}_row{row_idx}_pos{k}
"""
import argparse
import ast
import re
import pandas as pd


def _parse_list(val):
    """Parse a stringified Python list like "['A', 'B']" -> ['A', 'B']. Returns [] for NaN/empty."""
    if val is None:
        return []
    s = str(val)
    if not s or s == "nan":
        return []
    if s.startswith("[") and s.endswith("]"):
        # Replace bare nan tokens so ast can parse "[nan]" / "[nan, 'X']" etc.
        s_clean = re.sub(r"\bnan\b", "None", s)
        try:
            parsed = ast.literal_eval(s_clean)
        except (ValueError, SyntaxError):
            return []
        if not isinstance(parsed, (list, tuple)):
            parsed = [parsed]
        return [str(x) for x in parsed if x is not None]
    return [s]


MULTI_POS_KS = (1, 2, 3)


def emit_flat(df, tag, fh):
    seq_col, pid_col, name_col = "protein_sequence", "protein_id", "protein_name"
    df = df.reset_index(drop=True)
    df = df[df[seq_col].notna() & (df[seq_col].astype(str).str.len() > 0)].copy()
    df[seq_col] = df[seq_col].astype(str).str.rstrip("*")
    df = df[df[seq_col].str.len() > 0]

    safe_name = df[name_col].fillna("").astype(str).map(lambda s: re.sub(r"\s+", "_", s))
    ids = tag + "_rec" + df["record_id"].astype(str) + "_row" + df.index.astype(str)
    headers = (">" + ids
               + " protein_id=" + df[pid_col].fillna("").astype(str)
               + " name=" + safe_name)
    n = 0
    for h, s in zip(headers, df[seq_col]):
        fh.write(h + "\n" + s + "\n")
        n += 1
    return n, len(df)


def emit_multi_pos(df, tag, fh):
    df = df.reset_index(drop=True)
    df["_row_idx"] = df.index
    n_written = 0
    for k in MULTI_POS_KS:
        seq_col = f"{k}_pos_protein_sequences"
        pid_col = f"{k}_pos_protein_id"
        name_col = f"{k}_pos_protein_name"
        if seq_col not in df.columns:
            continue
        sub = df[df[seq_col].notna()].copy()
        if sub.empty:
            continue
        for row_idx, rec_id, seqs_raw, ids_raw, names_raw in zip(
            sub["_row_idx"], sub["record_id"], sub[seq_col],
            sub.get(pid_col, pd.Series([None] * len(sub))),
            sub.get(name_col, pd.Series([None] * len(sub))),
        ):
            seqs = _parse_list(seqs_raw)
            pids = _parse_list(ids_raw)
            names = _parse_list(names_raw)
            for i, seq in enumerate(seqs):
                seq = seq.rstrip("*")
                if not seq:
                    continue
                pid = pids[i] if i < len(pids) else ""
                name = names[i] if i < len(names) else ""
                safe_name = re.sub(r"\s+", "_", name)
                suffix = "" if len(seqs) == 1 else f"_alt{i}"
                header = (f">{tag}_rec{rec_id}_row{row_idx}_pos{k}{suffix}"
                          f" protein_id={pid} name={safe_name}")
                fh.write(header + "\n" + seq + "\n")
                n_written += 1
    return n_written, len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", action="append", required=True,
                    help="Repeatable. Format: TAG:SCHEMA:PATH (schema = flat|multi_pos). "
                         "e.g. slip:flat:/path/slippage_protein.csv")
    ap.add_argument("--fasta", required=True)
    args = ap.parse_args()

    with open(args.fasta, "w") as fh:
        for spec in args.input:
            try:
                tag, schema, path = spec.split(":", 2)
            except ValueError:
                raise SystemExit(f"--input must be TAG:SCHEMA:PATH, got {spec!r}")
            if schema == "multi_pos":
                cols = (["record_id"]
                        + [f"{k}_pos_protein_{f}"
                           for k in MULTI_POS_KS
                           for f in ("id", "name", "sequences")])
                df = pd.read_csv(path, usecols=lambda c: c in cols)
            elif schema == "flat":
                df = pd.read_csv(path, usecols=lambda c: c in
                                 {"record_id", "protein_id", "protein_name", "protein_sequence"})
            else:
                raise SystemExit(f"unknown schema {schema!r}")

            if schema == "flat":
                n, n_rows = emit_flat(df, tag, fh)
            else:
                n, n_rows = emit_multi_pos(df, tag, fh)
            print(f"[{tag}] {schema}: wrote {n:,} sequences from {n_rows:,} rows ({path})")

    print(f"-> {args.fasta}")


if __name__ == "__main__":
    main()
