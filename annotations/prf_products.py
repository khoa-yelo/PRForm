#!/usr/bin/env python3
"""
prf_products.py
───────────────
Programmed Ribosomal Frameshift (PRF) product nomination.

Given:
  • a nucleotide sequence (FASTA)
  • annotated gene/ORF coordinates (GFF3, BED, or simple TSV)
  • a PRF slippery-site position (1-based coordinate on the + strand)

This script generates the potential frameshifted fusion protein products for
each shift case: -1, +1, -2, +2.

Background
──────────
In a -1 PRF, the ribosome slips back 1 nt at the slippery site and then
continues translating in the new reading frame. The resulting protein is a
fusion of the 0-frame N-terminal portion (up to the slip site) with the new
reading frame C-terminal portion (from the slip site onward).

Similarly for +1 (ribosome advances 1 nt), -2 (back 2 nt), +2 (forward 2 nt).

Outputs
───────
  • FASTA of predicted fusion protein products
  • TSV summary table

Usage:
    python prf_products.py \
        -i genome.fasta \
        --gff annotations.gff3 \
        --prf-site 13468 \
        -o prf_products.fasta \
        --table 1

    # Or with simple TSV of ORFs (columns: name, start, end, strand):
    python prf_products.py \
        -i genome.fasta \
        --orfs orfs.tsv \
        --prf-site 13468 \
        -o prf_products.fasta
"""

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

from Bio import SeqIO
from Bio.Seq import Seq


@dataclass
class Gene:
    name: str
    start: int   # 1-based inclusive
    end: int     # 1-based inclusive
    strand: str  # '+' or '-'
    phase: int | None = 0
    seqid: str | None = None
    segment_count: int = 1
    feature_type: str = "CDS"
    group_key: str | None = None


SHIFT_OFFSETS = {
    "-1": -1,
    "+1": +1,
    "-2": -2,
    "+2": +2,
}


def parse_gff_genes(path: str) -> list[Gene]:
    """Parse CDS / gene features from a GFF3 file."""
    genes = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.strip().split("\t")
            if len(parts) < 9:
                continue
            feat_type = parts[2]
            if feat_type not in ("CDS", "gene", "ORF"):
                continue
            start = int(parts[3])
            end = int(parts[4])
            strand = parts[6]
            attrs = dict(item.split("=", 1) for item in parts[8].split(";") if "=" in item)
            name = attrs.get("Name") or attrs.get("ID") or "unknown"
            group_key = attrs.get("protein_id") or attrs.get("ID") or f"{start}:{end}"
            phase = (int(parts[7]) if parts[7] in {"0", "1", "2"} else None) if feat_type == "CDS" else 0
            genes.append(Gene(name=name, start=start, end=end, strand=strand, phase=phase,
                              seqid=parts[0], feature_type=feat_type, group_key=group_key))
    groups: dict[tuple[str | None, str, str, str | None], list[Gene]] = {}
    for gene in genes:
        groups.setdefault((gene.seqid, gene.strand, gene.feature_type, gene.group_key), []).append(gene)
    for group in groups.values():
        for gene in group:
            gene.segment_count = len(group)
    return genes


def parse_bed_genes(path: str) -> list[Gene]:
    """Parse genes from a BED file (0-based half-open)."""
    genes = []
    with open(path) as fh:
        reader = csv.reader(fh, delimiter="\t")
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            name = row[3] if len(row) > 3 else f"orf_{row[1]}_{row[2]}"
            strand = row[5] if len(row) > 5 else "+"
            # BED is 0-based half-open → convert to 1-based inclusive
            genes.append(Gene(name=name, start=int(row[1]) + 1, end=int(row[2]), strand=strand))
    return genes


def parse_tsv_genes(path: str) -> list[Gene]:
    """Parse genes from a simple TSV: name  start  end  strand."""
    genes = []
    with open(path) as fh:
        reader = csv.reader(fh, delimiter="\t")
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            genes.append(Gene(name=row[0], start=int(row[1]), end=int(row[2]), strand=row[3].strip()))
    return genes


def translate_to_first_stop(nt_seq: str, table: int) -> str:
    """Translate nt_seq codon-by-codon, stopping at the first stop codon."""
    protein = []
    for i in range(0, len(nt_seq) - 2, 3):
        codon = nt_seq[i : i + 3]
        aa = str(Seq(codon).translate(table=table))
        if aa == "*":
            break
        protein.append(aa)
    return "".join(protein)


def generate_prf_products(
    genome_seq: str,
    genes: list[Gene],
    prf_site: int,
    table: int = 1,
):
    """
    For each gene that spans the PRF site and each frameshift offset,
    produce the predicted fusion protein.

    Parameters
    ----------
    genome_seq : str  (1-indexed via slicing with -1 offset)
    genes : list of Gene (1-based inclusive coordinates on the input sequence)
    prf_site : int  (1-based candidate coordinate; the junction is the last
        base of the codon that contains it)
    table : int  (NCBI translation table)

    Yields (shift_label, gene_name, n_term, c_term, fusion_protein, details_dict)
    """
    # This is a hypothetical junction convention, not a claim that every model
    # peak denotes a codon end. A candidate inside a codon keeps its reported
    # coordinate; only the junction is taken from that codon's last base.
    seq = genome_seq.upper().replace("U", "T")
    seq_len = len(seq)
    rc_full = str(Seq(seq).reverse_complement())
    # A gene row repeats its CDS or spans that CDS's introns. Use it only where
    # no CDS/ORF row on the strand covers the site.
    cds_strands = {
        gene.strand for gene in genes
        if gene.feature_type != "gene" and gene.start <= prf_site <= gene.end
    }
    # A gene split into pieces is joined only where no one-piece CDS covers the
    # site, matching the browser's choice of coding context.
    single_cds_strands = {
        gene.strand for gene in genes
        if gene.feature_type != "gene" and gene.segment_count == 1 and gene.start <= prf_site <= gene.end
    }

    def emit(name, gene_start, gene_end, strand, n_term_aa, shifted, junction_site):
        for shift_label, c_term_aa in shifted.items():
            fusion = n_term_aa + c_term_aa
            details = {
                "gene": name,
                "gene_start": gene_start,
                "gene_end": gene_end,
                "strand": strand,
                "prf_site": prf_site,
                "junction_site": junction_site,
                "shift": shift_label,
                "n_term_len_aa": len(n_term_aa),
                "c_term_len_aa": len(c_term_aa),
                "fusion_len_aa": len(fusion),
            }
            yield shift_label, name, n_term_aa, c_term_aa, fusion, details

    for gene in genes:
        if gene.feature_type == "gene" and gene.strand in cds_strands:
            continue
        if gene.segment_count > 1 or gene.phase is None:
            # Pieces of a split gene are handled together below.
            continue
        if gene.strand not in {"+", "-"} or not (gene.start <= prf_site <= gene.end):
            continue
        oriented = seq if gene.strand == "+" else rc_full
        coding_start0 = (gene.start - 1 if gene.strand == "+" else seq_len - gene.end) + gene.phase
        site0 = prf_site - 1 if gene.strand == "+" else seq_len - prf_site
        reading = _reading_products(oriented, coding_start0, site0, table)
        if reading is None:
            continue
        boundary0, n_term_aa, shifted = reading
        junction_site = boundary0 if gene.strand == "+" else seq_len - boundary0 + 1
        yield from emit(gene.name, gene.start, gene.end, gene.strand, n_term_aa, shifted, junction_site)

    groups: dict[tuple[str | None, str, str, str | None], list[Gene]] = {}
    for gene in genes:
        if gene.segment_count > 1 and gene.feature_type != "gene" and gene.strand in {"+", "-"}:
            groups.setdefault((gene.seqid, gene.strand, gene.feature_type, gene.group_key), []).append(gene)
    for (_, strand, _, _), pieces in groups.items():
        if strand in single_cds_strands or not any(piece.start <= prf_site <= piece.end for piece in pieces):
            continue
        pieces = sorted(pieces, key=lambda piece: piece.start, reverse=strand == "-")
        if pieces[0].phase is None:
            continue
        transcript, oriented0, pieces_end = _joined_transcript(seq, rc_full, pieces, strand)
        site_oriented0 = prf_site - 1 if strand == "+" else seq_len - prf_site
        # A base shared by two pieces (an annotated slippage) counts at its first appearance.
        site_t = next((index for index in range(pieces_end) if oriented0[index] == site_oriented0), -1)
        reading = _reading_products(transcript, pieces[0].phase, site_t, table)
        if reading is None:
            continue
        boundary, n_term_aa, shifted = reading
        junction_oriented0 = oriented0[boundary - 1]
        junction_site = junction_oriented0 + 1 if strand == "+" else seq_len - junction_oriented0
        yield from emit(
            pieces[0].name, min(piece.start for piece in pieces), max(piece.end for piece in pieces),
            strand, n_term_aa, shifted, junction_site,
        )


def _reading_products(reading_seq: str, coding_start: int, site_index: int, table: int):
    """Shared peptide and shifted peptides along one reading sequence, or None.

    The frame shifts after the codon that contains `site_index`; the shared
    peptide must not contain a stop.
    """
    if site_index < coding_start:
        return None
    boundary = coding_start + ((site_index - coding_start) // 3 + 1) * 3
    if boundary > len(reading_seq):
        return None
    n_term_aa = str(Seq(reading_seq[coding_start:boundary]).translate(table=table))
    if "*" in n_term_aa:
        return None
    shifted = {}
    for shift_label, offset in SHIFT_OFFSETS.items():
        new_pos = boundary + offset
        if new_pos < 0:
            continue
        shifted[shift_label] = translate_to_first_stop(reading_seq[new_pos:], table)
    return boundary, n_term_aa, shifted


def _joined_transcript(seq: str, rc_full: str, pieces: list[Gene], strand: str):
    """Join a split gene's pieces (in reading order) and append the genome after the last piece.

    Returns the oriented letters, the oriented genome index of each letter, and
    the length of the joined pieces before the appended genome.
    """
    seq_len = len(seq)
    oriented = seq if strand == "+" else rc_full
    letters: list[str] = []
    oriented0: list[int] = []
    last_end0 = 0
    for piece in pieces:
        start0 = piece.start - 1 if strand == "+" else seq_len - piece.end
        end0 = piece.end if strand == "+" else seq_len - piece.start + 1
        letters.append(oriented[start0:end0])
        oriented0.extend(range(start0, end0))
        last_end0 = end0
    pieces_end = len(oriented0)
    letters.append(oriented[last_end0:])
    oriented0.extend(range(last_end0, seq_len))
    return "".join(letters), oriented0, pieces_end


def main():
    parser = argparse.ArgumentParser(
        description="Generate PRF (programmed ribosomal frameshift) fusion protein products."
    )
    parser.add_argument("-i", "--input", required=True, help="Input genome FASTA (single sequence).")
    parser.add_argument(
        "--prf-site",
        type=int,
        required=True,
        help="1-based candidate coordinate. The fusion junction is the last base of the codon containing it; the candidate is not moved.",
    )
    parser.add_argument("--record-id", help="FASTA record to translate; required for multi-record input.")
    parser.add_argument("-o", "--output", required=True, help="Output FASTA of fusion proteins.")
    parser.add_argument("--output-tsv", default=None, help="Output TSV summary table.")
    parser.add_argument("--table", type=int, default=1, help="NCBI translation table (default: 1).")
    parser.add_argument(
        "--strand",
        choices=("+", "-"),
        default=None,
        help="Only use annotations on this strand (default: consider both).",
    )

    gene_group = parser.add_mutually_exclusive_group(required=True)
    gene_group.add_argument("--gff", help="GFF3 file with CDS/gene annotations.")
    gene_group.add_argument("--bed", help="BED file with ORF coordinates.")
    gene_group.add_argument(
        "--orfs",
        help="Simple TSV file: name<TAB>start<TAB>end<TAB>strand  (1-based inclusive).",
    )
    parser.add_argument(
        "--shifts",
        default="-1,+1,-2,+2",
        help="Comma-separated list of frame shifts to compute (default: -1,+1,-2,+2).",
    )

    args = parser.parse_args()

    # ── Load genome ──
    records = list(SeqIO.parse(args.input, "fasta"))
    if not records:
        sys.exit("Error: no sequences found in input FASTA.")
    if args.record_id is not None:
        records = [record for record in records if record.id == args.record_id]
        if not records:
            sys.exit("Error: requested FASTA record was not found.")
    if len(records) != 1:
        sys.exit("Error: select one FASTA record with --record-id.")
    genome_seq = str(records[0].seq)

    # ── Load genes ──
    if args.gff:
        genes = parse_gff_genes(args.gff)
        genes = [gene for gene in genes if gene.seqid == records[0].id]
    elif args.bed:
        genes = parse_bed_genes(args.bed)
    else:
        genes = parse_tsv_genes(args.orfs)

    if not genes:
        sys.exit("Error: no genes/ORFs loaded from annotation file.")
    if args.strand is not None:
        genes = [gene for gene in genes if gene.strand == args.strand]

    # Filter requested shifts
    requested = {s.strip() for s in args.shifts.split(",")}
    global SHIFT_OFFSETS
    SHIFT_OFFSETS = {k: v for k, v in SHIFT_OFFSETS.items() if k in requested}

    # ── Generate products ──
    out_fa = open(args.output, "w")
    out_tsv = open(args.output_tsv, "w") if args.output_tsv else None
    if out_tsv:
        out_tsv.write(
            "gene\tgene_start\tgene_end\tstrand\tprf_site\tjunction_site\tshift\t"
            "n_term_len_aa\tc_term_len_aa\tfusion_len_aa\n"
        )

    count = 0
    for shift_label, gene_name, n_term, c_term, fusion, details in generate_prf_products(
        genome_seq, genes, args.prf_site, table=args.table
    ):
        count += 1
        header = (
            f">{gene_name}_PRF{shift_label} "
            f"site={args.prf_site} junction={details['junction_site']} nterm={details['n_term_len_aa']}aa "
            f"cterm={details['c_term_len_aa']}aa total={details['fusion_len_aa']}aa"
        )
        out_fa.write(f"{header}\n{fusion}\n")

        if out_tsv:
            vals = [str(details[k]) for k in [
                "gene", "gene_start", "gene_end", "strand", "prf_site", "junction_site",
                "shift", "n_term_len_aa", "c_term_len_aa", "fusion_len_aa",
            ]]
            out_tsv.write("\t".join(vals) + "\n")

    out_fa.close()
    if out_tsv:
        out_tsv.close()

    print(f"Generated {count} PRF fusion product(s).")
    print(f"  Protein FASTA: {args.output}")
    if args.output_tsv:
        print(f"  Summary TSV:   {args.output_tsv}")

    if count == 0:
        print(
            "\nNote: No products generated. A preview requires one contiguous CDS/ORF "
            "with a known phase, a complete codon at the candidate, and no earlier "
            "in-frame stop. The candidate position was not moved."
        )


if __name__ == "__main__":
    main()
