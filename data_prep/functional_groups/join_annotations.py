#!/usr/bin/env python
"""Join eggNOG-mapper annotations (computed on cluster reps) back to per-input CSVs.

The mmseqs cluster.tsv and emapper annotations cover sequences from one or more
source CSVs. FASTA IDs were assigned by csv_to_fasta.py with a source TAG prefix
so we can route members back to the right input.

For flat-schema inputs the output mirrors the source CSV with rep_id and emapper
columns appended (one row per input row).

For multi_pos-schema inputs the output is wide: one row per input row, with
pos{k}_rep_id and pos{k}_<field> columns for k in {1,2,3} and a configurable
list of emapper fields.
"""
import argparse
import pandas as pd


EMAPPER_HEADER_PREFIX = "#query"
DEFAULT_WIDE_FIELDS = ["COG_category", "Description", "Preferred_name", "PFAMs", "GOs", "KEGG_ko"]
MULTI_POS_KS = (1, 2, 3)


def read_emapper(path: str) -> pd.DataFrame:
    with open(path) as fh:
        header = None
        for line in fh:
            if line.startswith(EMAPPER_HEADER_PREFIX):
                header = line.lstrip("#").rstrip("\n").split("\t")
                break
        if header is None:
            raise ValueError(f"no '#query' header in {path}")
    df = pd.read_csv(path, sep="\t", comment="#", names=header, dtype=str, keep_default_na=False)
    df = df.rename(columns={"query": "rep_id"})
    return df


def join_flat(csv_path, tag, clusters, ann, out_path):
    src = pd.read_csv(csv_path).reset_index(drop=True)
    src["row_idx"] = (f"{tag}_rec" + src["record_id"].astype(str)
                      + "_row" + src.index.astype(str))
    merged = src.merge(clusters, on="row_idx", how="left").merge(ann, on="rep_id", how="left")
    merged.to_csv(out_path, index=False)
    print(f"[{tag}] flat -> {out_path}  ({len(merged):,} rows)")


def join_multi_pos(csv_path, tag, clusters, ann, fields, out_path):
    src = pd.read_csv(csv_path).reset_index(drop=True)
    src["_row_idx"] = src.index

    # clusters: row_idx (member) -> rep_id ; ann: rep_id -> fields
    cluster_map = clusters.set_index("row_idx")["rep_id"]
    ann_idx = ann.set_index("rep_id")
    keep_fields = [f for f in fields if f in ann_idx.columns]
    missing = [f for f in fields if f not in ann_idx.columns]
    if missing:
        print(f"[{tag}] warning: emapper fields not present, skipping: {missing}")

    out = src.copy()
    for k in MULTI_POS_KS:
        member_ids = (f"{tag}_rec" + out["record_id"].astype(str)
                      + "_row" + out["_row_idx"].astype(str)
                      + f"_pos{k}")
        seq_col = f"{k}_pos_protein_sequences"
        if seq_col in out.columns:
            has_seq = out[seq_col].notna() & (out[seq_col].astype(str).str.len() > 0)
            member_ids = member_ids.where(has_seq, other=pd.NA)

        rep_ids = member_ids.map(cluster_map)
        out[f"pos{k}_rep_id"] = rep_ids.values
        for f in keep_fields:
            out[f"pos{k}_{f}"] = rep_ids.map(ann_idx[f]).values

    out = out.drop(columns=["_row_idx"])
    out.to_csv(out_path, index=False)
    n_annot = sum(out[f"pos{k}_rep_id"].notna().sum() for k in MULTI_POS_KS)
    print(f"[{tag}] multi_pos -> {out_path}  ({len(out):,} rows, {n_annot:,} annotated positions)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", action="append", required=True,
                    help="Repeatable. Format: TAG:SCHEMA:CSV:OUT  (schema=flat|multi_pos)")
    ap.add_argument("--cluster-tsv", required=True)
    ap.add_argument("--emapper", required=True)
    ap.add_argument("--wide-fields", default=",".join(DEFAULT_WIDE_FIELDS),
                    help="comma-separated emapper fields to widen for multi_pos")
    args = ap.parse_args()

    clusters = pd.read_csv(args.cluster_tsv, sep="\t", names=["rep_id", "row_idx"], dtype=str)
    n_clusters = clusters["rep_id"].nunique()
    print(f"{len(clusters):,} cluster members across {n_clusters:,} clusters")

    ann = read_emapper(args.emapper)
    print(f"{len(ann):,} representatives annotated by eggNOG-mapper "
          f"({len(ann) / n_clusters:.1%} of clusters)")

    fields = [f.strip() for f in args.wide_fields.split(",") if f.strip()]

    for spec in args.input:
        try:
            tag, schema, csv_path, out_path = spec.split(":", 3)
        except ValueError:
            raise SystemExit(f"--input must be TAG:SCHEMA:CSV:OUT, got {spec!r}")
        if schema == "flat":
            join_flat(csv_path, tag, clusters, ann, out_path)
        elif schema == "multi_pos":
            join_multi_pos(csv_path, tag, clusters, ann, fields, out_path)
        else:
            raise SystemExit(f"unknown schema {schema!r}")


if __name__ == "__main__":
    main()
