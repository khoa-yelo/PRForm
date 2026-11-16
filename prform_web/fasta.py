from __future__ import annotations

import gzip
import io
import re
from dataclasses import dataclass, field
from pathlib import Path


IUPAC_NT = set("ACGTUNRYSWKMBDHVacgtunryswkmbdhv")
HEADER_SAFE_RE = re.compile(r"[\x00-\x1f\x7f]+")
ACCESSION_SAFE_RE = re.compile(r"^[A-Za-z0-9._-]+$")
UNSAFE_ID_CHARACTER_RE = re.compile(r"[^A-Za-z0-9._-]")


@dataclass(frozen=True)
class FastaRecord:
    accession_id: str
    description: str
    sequence: str
    # The record name as submitted, before unsafe characters were replaced.
    original_id: str | None = field(default=None, compare=False)

    @property
    def length(self) -> int:
        return len(self.sequence)


def normalize_accession_id(accession_id: str) -> str:
    """Replace characters that cannot appear in links (for example : ; / |) with underscores."""
    return UNSAFE_ID_CHARACTER_RE.sub("_", accession_id)


def sanitize_header(header: str) -> str:
    cleaned = HEADER_SAFE_RE.sub(" ", header).strip() or "record"
    accession_id = cleaned.split()[0]
    # Keep the stored header and parsed ID identical without changing metadata.
    return normalize_accession_id(accession_id) + cleaned[len(accession_id):]


def read_upload_bytes(filename: str, content: bytes, max_upload_bytes: int, *, label: str = "FASTA") -> str:
    if len(content) > max_upload_bytes:
        raise ValueError("Upload exceeds the 20 MB raw upload limit.")
    if filename.lower().endswith((".gz", ".gzip")):
        return read_gzip_upload(content, max_upload_bytes, label=label)
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Uploaded {label} must be valid UTF-8 text or gzip-compressed UTF-8 text.") from exc


def read_gzip_upload(content: bytes, max_upload_bytes: int, *, label: str) -> str:
    chunks: list[bytes] = []
    total = 0
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(content)) as handle:
            while True:
                chunk = handle.read(min(1024 * 1024, max_upload_bytes + 1 - total))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_upload_bytes:
                    raise ValueError(f"Decompressed {label} exceeds the 20 MB raw upload limit.")
                chunks.append(chunk)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not gzip-decompress uploaded {label}.") from exc

    try:
        return b"".join(chunks).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Uploaded {label} must be valid UTF-8 text or gzip-compressed UTF-8 text.") from exc


def parse_fasta_text(text: str) -> list[FastaRecord]:
    records: list[FastaRecord] = []
    header: str | None = None
    original_id: str | None = None
    chunks: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append(_make_record(header, chunks, original_id))
            header = sanitize_header(line[1:])
            original_id = (HEADER_SAFE_RE.sub(" ", line[1:]).strip() or "record").split()[0]
            chunks = []
            continue
        if header is None:
            raise ValueError("FASTA sequence data appeared before the first header line.")
        chunks.append("".join(line.split()))

    if header is not None:
        records.append(_make_record(header, chunks, original_id))
    if not records:
        raise ValueError("No FASTA records were found.")
    return records


def _make_record(header: str, chunks: list[str], original_id: str | None = None) -> FastaRecord:
    sequence = "".join(chunks)
    if not sequence:
        raise ValueError(f"FASTA record '{header}' is missing sequence data.")
    accession_id = header.split()[0]
    return FastaRecord(accession_id=accession_id, description=header, sequence=sequence, original_id=original_id or accession_id)


def validate_records(records: list[FastaRecord], *, max_records: int, max_record_bases: int, max_total_bases: int) -> None:
    if len(records) > max_records:
        raise ValueError(f"Submission has {len(records)} records; the limit is {max_records}.")
    total = 0
    seen: dict[str, str] = {}
    for record in records:
        submitted = record.original_id or record.accession_id
        if record.accession_id in seen:
            if seen[record.accession_id] != submitted:
                raise ValueError(
                    f"Record names '{seen[record.accession_id]}' and '{submitted}' both become "
                    f"'{record.accession_id}' once unsupported characters are replaced; give them distinct names."
                )
            raise ValueError(f"Duplicate FASTA record id '{record.accession_id}' is not supported.")
        if not ACCESSION_SAFE_RE.match(record.accession_id):
            raise ValueError(
                f"Record id '{record.accession_id}' is not URL-safe; use only letters, numbers, dots, underscores, and dashes."
            )
        seen[record.accession_id] = submitted
        if record.length > max_record_bases:
            raise ValueError(
                f"Record '{record.accession_id}' is {record.length:,} bp; the per-record limit is {max_record_bases:,} bp."
            )
        for index, base in enumerate(record.sequence, start=1):
            if base not in IUPAC_NT:
                raise ValueError(
                    f"Record '{record.accession_id}' contains unsupported character '{base}' at position {index}."
                )
        total += record.length
    if total > max_total_bases:
        raise ValueError(f"Submission has {total:,} bp total; the limit is {max_total_bases:,} bp.")


def write_fasta(records: list[FastaRecord], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(f">{record.description}\n")
            sequence = record.sequence.upper().replace("U", "T")
            for start in range(0, len(sequence), 80):
                handle.write(sequence[start:start + 80] + "\n")
