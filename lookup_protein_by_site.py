"""
lookup_protein_by_site.py
--------------------------
Reads a CSV file containing (at minimum) columns:
    accession_id, record_id, nucleotide_site

For each row, looks up which protein CDS covers that nucleotide position
and appends protein_id, protein_name, and protein_sequence columns.

All other columns in the input CSV are preserved as-is.
Rows that fall in intergenic regions get empty protein fields.

Usage
-----
python lookup_protein_by_site.py \\
    --gff  genomic.gff \\
    --faa  protein.faa \\
    --csv  input.csv \\
    --out  output.csv

# Column names default to accession_id / record_id / nucleotide_site.
# Override if your CSV uses different names:
python lookup_protein_by_site.py \\
    --gff genomic.gff --faa protein.faa --csv input.csv \\
    --col-accession Accession --col-site Position --out output.csv

Output columns
--------------
<all original columns> | protein_id | protein_name | protein_sequence
"""

import argparse
import csv
import re
import sys
from collections import defaultdict


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def parse_gff(gff_path):
    """
    Parse CDS features from a GFF3 file.

    Returns a list of dicts, each with:
        accession_id, record_id, protein_id, protein_name, start, end
    Coordinates are 1-based and inclusive (as stored in GFF3).
    """
    cds_records = []
    with open(gff_path) as fh:
        for line in fh:
            if line.startswith("#") or "\t" not in line:
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9 or cols[2] != "CDS":
                continue
            accession_id = cols[0]
            start        = int(cols[3])
            end          = int(cols[4])
            attrs        = cols[8]
            protein_id   = _attr(attrs, "protein_id")
            locus_tag    = _attr(attrs, "locus_tag")
            product      = _attr(attrs, "product")
            if protein_id:
                cds_records.append({
                    "accession_id": accession_id,
                    "record_id":    locus_tag or "",
                    "protein_id":   protein_id,
                    "protein_name": product or "",
                    "start":        start,
                    "end":          end,
                })
    return cds_records


def parse_faa(faa_path):
    """
    Parse a FASTA protein file.

    Returns a dict: protein_id -> sequence string.
    """
    sequences = {}
    current_id = None
    buf = []
    with open(faa_path) as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith(">"):
                if current_id:
                    sequences[current_id] = "".join(buf)
                current_id = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
    if current_id:
        sequences[current_id] = "".join(buf)
    return sequences


def _attr(attrs_str, key):
    """Extract a single attribute value from a GFF3 attribute string."""
    m = re.search(rf'(?:^|;){re.escape(key)}=([^;]+)', attrs_str)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# Lookup index
# ---------------------------------------------------------------------------

def build_index(cds_records):
    """
    Build a per-accession list of CDS records for interval lookup.
    For small/medium genomes a linear scan is fast enough.
    For very large genomes, swap in an interval tree (e.g. the 'intervaltree' package).
    """
    index = defaultdict(list)
    for rec in cds_records:
        index[rec["accession_id"]].append(rec)
    return index


def lookup_site(index, faa_sequences, accession_id, site):
    """
    Return all CDS records that overlap `site` on `accession_id`.
    `site` is 1-based.  Returns a list (may have >1 entry for overlapping genes).
    """
    hits = []
    for rec in index.get(accession_id, []):
        if rec["start"] <= site <= rec["end"]:
            hits.append({
                "protein_id":       rec["protein_id"],
                "protein_name":     rec["protein_name"],
                "protein_sequence": faa_sequences.get(rec["protein_id"], ""),
            })
    if not hits:
        hits.append({
            "protein_id":       "",
            "protein_name":     "intergenic",
            "protein_sequence": "",
        })
    return hits


# ---------------------------------------------------------------------------
# CSV processing
# ---------------------------------------------------------------------------

PROTEIN_FIELDS = ["protein_id", "protein_name", "protein_sequence"]


def process_csv(csv_path, index, faa_sequences,
                col_accession, col_site, out_path):
    """
    Read input CSV, look up protein for each row, write enriched CSV.
    All original columns are preserved; protein columns are appended.
    If a site overlaps multiple CDS the input row is duplicated once per hit.
    """
    with open(csv_path, newline="") as in_fh:
        reader = csv.DictReader(in_fh)

        # Validate required columns exist
        required = {col_accession, col_site}
        missing  = required - set(reader.fieldnames or [])
        if missing:
            sys.exit(
                f"ERROR: column(s) not found in CSV: {missing}\n"
                f"Available columns: {reader.fieldnames}"
            )

        out_fields = reader.fieldnames + PROTEIN_FIELDS

        out_fh  = open(out_path, "w", newline="") if out_path else sys.stdout
        writer  = csv.DictWriter(out_fh, fieldnames=out_fields)
        writer.writeheader()

        row_count = out_count = 0
        for row in reader:
            row_count += 1
            accession_id = row[col_accession].strip()
            try:
                site = int(row[col_site])
            except ValueError:
                sys.exit(
                    f"ERROR: non-integer value '{row[col_site]}' in column "
                    f"'{col_site}' at input row {row_count + 1}"
                )

            for hit in lookup_site(index, faa_sequences, accession_id, site):
                writer.writerow({**row, **hit})
                out_count += 1

        if out_path:
            out_fh.close()
            print(
                f"Done: {row_count} input rows → {out_count} output rows "
                f"saved to {out_path}",
                file=sys.stderr,
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Annotate a CSV with protein info based on nucleotide site."
    )
    parser.add_argument("--gff", required=True, help="Path to genomic.gff")
    parser.add_argument("--faa", required=True, help="Path to protein.faa")
    parser.add_argument("--csv", required=True, help="Path to input CSV file")
    parser.add_argument("--out", default=None,  help="Output CSV path (default: stdout)")

    parser.add_argument(
        "--col-accession", default="accession_id", metavar="COL",
        help="CSV column name for accession ID (default: accession_id)"
    )
    parser.add_argument(
        "--col-site", default="nucleotide_site", metavar="COL",
        help="CSV column name for nucleotide position (default: nucleotide_site)"
    )

    args = parser.parse_args()

    cds_records   = parse_gff(args.gff)
    faa_sequences = parse_faa(args.faa)
    index         = build_index(cds_records)

    process_csv(
        csv_path      = args.csv,
        index         = index,
        faa_sequences = faa_sequences,
        col_accession = args.col_accession,
        col_site      = args.col_site,
        out_path      = args.out,
    )


if __name__ == "__main__":
    main()
