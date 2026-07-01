from __future__ import annotations


ANNOTATION_FEATURE_TYPES = {"CDS", "gene", "ORF"}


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
