from __future__ import annotations

from .fasta import normalize_accession_id, sanitize_header


ANNOTATION_FEATURE_TYPES = {"CDS", "gene", "ORF"}


def normalize_gff_sequence_ids(text: str) -> str:
    """Keep GFF sequence references aligned with normalized FASTA headers."""
    original_ids: dict[str, str] = {}

    def normalize(seqid: str) -> str:
        normalized = normalize_accession_id(seqid)
        original = original_ids.setdefault(normalized, seqid)
        if original != seqid:
            raise ValueError(
                f"GFF sequence IDs '{original}' and '{seqid}' both normalize to '{normalized}'."
            )
        return normalized

    lines: list[str] = []
    in_fasta = False
    for raw_line in text.splitlines(keepends=True):
        line = raw_line.strip()
        if line == "##FASTA":
            in_fasta = True
        elif in_fasta:
            if line.startswith(">"):
                header = line[1:].strip()
                if header:
                    normalize(header.split()[0])
                raw_line = raw_line.replace(line, f">{sanitize_header(header)}", 1)
        elif line.startswith("##sequence-region"):
            parts = line.split()
            if len(parts) >= 2:
                raw_line = raw_line.replace(parts[1], normalize(parts[1]), 1)
        elif line and not line.startswith("#"):
            fields = raw_line.split("\t")
            if len(fields) >= 9:
                seqid = fields[0].strip()
                fields[0] = fields[0].replace(seqid, normalize(seqid), 1)
                raw_line = "\t".join(fields)
        lines.append(raw_line)
    return "".join(lines)


def extract_embedded_fasta_text(text: str) -> str | None:
    in_fasta = False
    fasta_lines: list[str] = []

    for raw_line in text.splitlines():
        if in_fasta:
            fasta_lines.append(raw_line)
            continue
        if raw_line.strip() == "##FASTA":
            in_fasta = True

    if not fasta_lines:
        return None

    fasta_text = "\n".join(fasta_lines).strip()
    return fasta_text or None


def extract_gff_sequence_ids(text: str) -> set[str]:
    sequence_ids: set[str] = set()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "##FASTA":
            break
        if line.startswith("##sequence-region"):
            parts = line.split()
            if len(parts) >= 2:
                sequence_ids.add(parts[1])
            continue
        if line.startswith("#"):
            continue

        fields = line.split("\t")
        if len(fields) >= 9 and fields[2].strip() in ANNOTATION_FEATURE_TYPES:
            sequence_ids.add(fields[0].strip())

    return sequence_ids


def validate_gff_text(text: str, *, accession_ids: set[str]) -> None:
    saw_feature = False
    matched_accession = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "##FASTA":
            break
        if line.startswith("#"):
            continue

        fields = line.split("\t")
        if len(fields) < 9:
            continue

        feature_type = fields[2].strip()
        if feature_type not in ANNOTATION_FEATURE_TYPES:
            continue

        saw_feature = True
        seqid = fields[0].strip()
        try:
            start = int(fields[3])
            end = int(fields[4])
        except ValueError as exc:
            raise ValueError("Uploaded GFF has a feature row with non-integer coordinates.") from exc

        if start < 1 or end < 1:
            raise ValueError("Uploaded GFF has a feature row with coordinates below 1.")
        if accession_ids and seqid in accession_ids:
            matched_accession = True

    if not saw_feature:
        raise ValueError("Uploaded GFF did not contain any CDS, gene, or ORF features.")
    if accession_ids and not matched_accession:
        raise ValueError("Uploaded GFF sequence IDs do not match the submitted FASTA record IDs.")
