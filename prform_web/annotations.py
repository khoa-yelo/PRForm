from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import unquote_plus

from .gff import ANNOTATION_FEATURE_TYPES


# Prodigal's single-genome mode refuses contigs below this length.  Prokka
# 1.15.6 has two defects that prevent its advertised --metagenome mode from
# helping these inputs: it still selects Prodigal single mode, and its GNU
# Parallel BLASTP pipe can fail before product annotation.  Keep this narrowly
# scoped to a short sequence after ordinary Prokka produced no CDS features.
_SHORT_SEQUENCE_PROKKA_MAX_NT = 20_000
_PROKKA_PRODIGAL_MODE_BUG = "($totalbp >= 100000 && !$metagenome) || defined $prodigaltf"
_PROKKA_PRODIGAL_MODE_FIX = "($totalbp >= 100000 && !$metagenome) || $prodigaltf"
_PROKKA_PARALLEL_BLAST_BLOCK = re.compile(
    r"(?m)^(?P<indent>[ \t]*)\"cat \\Q\$faa_name\\E \| \$\{PARALLELCMD\}\$paropts --block \$bsize --recstart '>' --pipe\"\.\s*\n"
    r"\s*\" \$cmd > \\Q\$bls_name\\E 2> /dev/null\"\s*$"
)


def run_prokka_annotation(fasta_path: Path, output_dir: Path, threads: int) -> Path | None:
    """Run Prokka and handle short inputs that produce no CDS rows.

    Prokka can complete successfully while producing a header/FASTA-only GFF
    for short or unusual viral genomes.  For inputs below Prodigal's
    single-genome minimum, a temporary compatibility copy of the installed
    Prokka 1.15.6 launcher is used when its two known buggy source fragments
    are present.  That copy selects Prodigal metagenome mode and serializes the
    small BLASTP input, allowing normal Prokka product annotation.  It is never
    installed or persisted.  If that compatibility retry cannot yield CDS
    features, direct Prodigal metagenome mode remains the coordinate-only
    fallback.  Retry directories are separate for diagnostics.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    prokka = shutil.which("prokka")
    if prokka is None:
        (output_dir / "prokka_error.txt").write_text("prokka was not found on PATH.\n", encoding="utf-8")
        return None

    cmd = _prokka_wrapper_command(fasta_path, output_dir, threads)
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        (output_dir / "prokka_error.txt").write_text(
            (result.stdout or "") + "\n" + (result.stderr or ""),
            encoding="utf-8",
        )
        return None

    gff = output_dir / "prokka.gff"
    if not gff.exists():
        return None

    normal_features, normal_cds = _gff_annotation_counts(gff)
    if normal_cds:
        return gff

    compatibility_gff = _run_short_sequence_prokka_compatibility(
        prokka=prokka,
        fasta_path=fasta_path,
        output_dir=output_dir,
        threads=threads,
    )
    if compatibility_gff is not None:
        return compatibility_gff

    prodigal = shutil.which("prodigal")
    if prodigal is None:
        if normal_features:
            return gff
        (output_dir / "prokka_error.txt").write_text(
            "Prokka completed without CDS features and prodigal was not found for the metagenome fallback.\n",
            encoding="utf-8",
        )
        return None

    fallback_dir = output_dir / "metagenome"
    fallback_dir.mkdir(parents=True, exist_ok=True)
    fallback_gff = fallback_dir / "prokka.gff"
    fallback_cmd = _prodigal_metagenome_command(prodigal, fasta_path, fallback_gff)
    fallback = subprocess.run(fallback_cmd, capture_output=True, text=True, check=False)
    fallback_features, fallback_cds = _gff_annotation_counts(fallback_gff)
    if fallback.returncode == 0 and fallback_cds:
        return fallback_gff

    # Keep a non-CDS primary annotation if Prokka did create one, but never
    # publish a header-only GFF as the job's annotation artifact.
    if normal_features:
        return gff

    (output_dir / "prokka_error.txt").write_text(
        "Prokka completed without CDS features; direct Prodigal metagenome fallback did not produce usable annotation features.\n"
        f"normal_features={normal_features} normal_cds={normal_cds} "
        f"fallback_features={fallback_features} fallback_cds={fallback_cds} "
        f"fallback_returncode={fallback.returncode}\n"
        + (fallback.stdout or "")
        + "\n"
        + (fallback.stderr or ""),
        encoding="utf-8",
    )
    return None


def _prokka_wrapper_command(
    fasta_path: Path,
    output_dir: Path,
    threads: int,
    *,
    metagenome: bool = False,
    prokka_executable: Path | None = None,
    prokka_dbdir: Path | None = None,
    strict_annotation: bool = False,
) -> list[str]:
    script = Path(__file__).resolve().parents[1] / "annotations" / "virus_annotate.py"
    cmd = [
        sys.executable,
        str(script),
        "-i",
        str(fasta_path),
        "-o",
        str(output_dir),
        "--threads",
        str(threads),
        "--prefix",
        "prokka",
        "-f",
    ]
    if metagenome:
        cmd.append("--metagenome")
    if prokka_executable is not None:
        cmd += ["--prokka-executable", str(prokka_executable)]
    if prokka_dbdir is not None:
        cmd += ["--prokka-dbdir", str(prokka_dbdir)]
    if strict_annotation:
        cmd.append("--strict-annotation")
    return cmd


def _prodigal_metagenome_command(prodigal: str, fasta_path: Path, gff_path: Path) -> list[str]:
    """Build the direct Prodigal fallback command with an explicit meta mode."""
    return [
        prodigal,
        "-i",
        str(fasta_path),
        "-o",
        str(gff_path),
        "-f",
        "gff",
        "-p",
        "meta",
        "-q",
    ]


def _run_short_sequence_prokka_compatibility(
    *,
    prokka: str,
    fasta_path: Path,
    output_dir: Path,
    threads: int,
) -> Path | None:
    """Return a full Prokka short-sequence retry GFF when safely supported.

    The source check deliberately makes this opt-in by exact launcher content:
    another Prokka version takes the existing direct-Prodigal fallback instead.
    """
    if _fasta_nucleotide_count(fasta_path) > _SHORT_SEQUENCE_PROKKA_MAX_NT:
        return None

    prokka_dbdir = _prokka_database_dir(prokka)
    if prokka_dbdir is None:
        return None

    launcher = _write_short_sequence_prokka_launcher(prokka, output_dir)
    if launcher is None:
        return None

    compatibility_dir = output_dir / "metagenome-prokka"
    try:
        command = _prokka_wrapper_command(
            fasta_path,
            compatibility_dir,
            threads,
            metagenome=True,
            prokka_executable=launcher,
            prokka_dbdir=prokka_dbdir,
            strict_annotation=True,
        )
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as error:
        compatibility_dir.mkdir(parents=True, exist_ok=True)
        (compatibility_dir / "prokka_compat_error.txt").write_text(f"{error}\n", encoding="utf-8")
        return None
    finally:
        launcher.unlink(missing_ok=True)

    compatibility_gff = compatibility_dir / "prokka.gff"
    compatibility_features, compatibility_cds = _gff_annotation_counts(compatibility_gff)
    if result.returncode == 0 and compatibility_cds:
        return compatibility_gff

    compatibility_dir.mkdir(parents=True, exist_ok=True)
    (compatibility_dir / "prokka_compat_error.txt").write_text(
        f"returncode={result.returncode} features={compatibility_features} cds={compatibility_cds}\n"
        + (result.stdout or "")
        + "\n"
        + (result.stderr or ""),
        encoding="utf-8",
    )
    return None


def _fasta_nucleotide_count(fasta_path: Path) -> int:
    """Count non-header, non-whitespace FASTA characters without parsing IDs."""
    try:
        with fasta_path.open("r", encoding="utf-8", errors="replace") as handle:
            return sum(
                len("".join(line.split()))
                for line in handle
                if not line.lstrip().startswith(">")
            )
    except OSError:
        return 0


def _prokka_database_dir(prokka: str) -> Path | None:
    """Locate the database used by the installed Prokka launcher.

    The compatibility launcher lives in a job directory, so Prokka's ``FindBin``
    default would otherwise look for a database beside that temporary file.
    Prefer an explicitly configured database, then the standard Conda layout.
    """
    configured = os.getenv("PROKKA_DBDIR")
    candidates = [Path(configured)] if configured else []
    try:
        candidates.append(Path(prokka).resolve().parent.parent / "db")
    except OSError:
        return None
    return next((candidate for candidate in candidates if candidate.is_dir()), None)


def _write_short_sequence_prokka_launcher(prokka: str, output_dir: Path) -> Path | None:
    """Create a per-run patched Prokka 1.15.6 launcher, or return ``None``.

    The replacement is deliberately exact and temporary.  It corrects the
    empty-string ``defined`` check that forces Prodigal single mode and replaces
    only Prokka's CDS BLASTP GNU Parallel pipe with its equivalent serial pipe.
    The serial command preserves Prokka's default pairwise BLAST output, which
    its existing ``Bio::SearchIO`` parser consumes unchanged.
    """
    try:
        source = Path(prokka).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    if source.count(_PROKKA_PRODIGAL_MODE_BUG) != 1:
        return None
    patched = source.replace(_PROKKA_PRODIGAL_MODE_BUG, _PROKKA_PRODIGAL_MODE_FIX)
    def serial_block(match: re.Match[str]) -> str:
        return (
            f'{match.group("indent")}"cat \\Q$faa_name\\E | $cmd > \\Q$bls_name\\E '
            '2> \\Q$outdir/$outname.stderr\\E"'
        )

    patched, parallel_replacements = _PROKKA_PARALLEL_BLAST_BLOCK.subn(serial_block, patched)
    if parallel_replacements != 1:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    fd, launcher_name = tempfile.mkstemp(prefix="prokka-short-sequence-", suffix=".pl", dir=output_dir)
    launcher = Path(launcher_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(patched)
        original_mode = Path(prokka).stat().st_mode
        launcher.chmod((original_mode & 0o777) | 0o100)
    except OSError:
        launcher.unlink(missing_ok=True)
        return None
    return launcher


def _gff_annotation_counts(gff_path: Path) -> tuple[int, int]:
    """Return (annotation-feature rows, CDS rows), excluding the FASTA block."""
    if not gff_path.exists():
        return 0, 0

    feature_count = 0
    cds_count = 0
    try:
        lines = gff_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return 0, 0

    for raw_line in lines:
        line = raw_line.strip()
        if line == "##FASTA":
            break
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 9:
            continue
        feature_type = fields[2].strip()
        if feature_type in ANNOTATION_FEATURE_TYPES:
            feature_count += 1
        if feature_type == "CDS":
            cds_count += 1

    return feature_count, cds_count


def build_six_frame_json(fasta_path: Path, output_dir: Path) -> Path:
    from Bio import SeqIO
    from annotations.orf_finder import find_all_orfs
    from annotations.six_frame_translate import six_frame_translate

    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"records": {}}
    fasta_records: list[tuple[str, str, str]] = []
    for record in SeqIO.parse(str(fasta_path), "fasta"):
        frame_payload: dict[str, Any] = {}
        for frame_label, protein in six_frame_translate(record.seq, table=1):
            fasta_records.append((record.id, frame_label, protein))
            stops = []
            for aa_index, aa in enumerate(protein):
                if aa == "*":
                    if frame_label.startswith("+"):
                        nt_pos = (int(frame_label[1]) - 1) + (aa_index * 3) + 1
                    else:
                        nt_pos = len(record.seq) - ((int(frame_label[1]) - 1) + (aa_index * 3))
                    stops.append(nt_pos)
            frame_payload[frame_label] = {"aa": protein, "stops": stops, "orfs": []}

        for orf in find_all_orfs(record, min_len=75, table=1):
            label = f"{orf.strand}{orf.frame}"
            frame_payload.setdefault(label, {"aa": "", "stops": [], "orfs": []})
            frame_payload[label]["orfs"].append(_orf_payload(orf))
        payload["records"][record.id] = {"frames": frame_payload}

    path = output_dir / "sixframe.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fasta_path_out = output_dir / "six_frame.fasta"
    with fasta_path_out.open("w", encoding="utf-8", newline="\n") as handle:
        for record_id, frame_label, protein in fasta_records:
            handle.write(f">{record_id}_frame{frame_label}\n{protein}\n")
    return path


def _orf_payload(orf: Any) -> dict[str, Any]:
    """Return explicit 1-based ORF spans for browser display.

    `orf_finder.py` stores start/end as 0-based/end-exclusive and includes the
    stop codon in the interval when a stop was found. The browser needs the
    coding span separately so the colored ORF bar does not cover the stop tick.
    """
    raw_start = int(orf.start) + 1
    raw_end = int(orf.end)
    coding_nt_length = max(0, len(orf.aa_seq) * 3)
    raw_nt_length = max(0, raw_end - raw_start + 1)
    has_stop = raw_nt_length >= coding_nt_length + 3

    if coding_nt_length == 0:
        coding_start = raw_start
        coding_end = raw_end
    elif orf.strand == "-":
        coding_start = raw_end - coding_nt_length + 1
        coding_end = raw_end
    else:
        coding_start = raw_start
        coding_end = raw_start + coding_nt_length - 1

    payload = {
        "start": raw_start,
        "end": raw_end,
        "coding_start": coding_start,
        "coding_end": coding_end,
        "strand": orf.strand,
        "frame": int(orf.frame),
        "aa": orf.aa_seq,
    }
    if has_stop:
        if orf.strand == "-":
            payload["stop_start"] = raw_start
            payload["stop_end"] = coding_start - 1
        else:
            payload["stop_start"] = coding_end + 1
            payload["stop_end"] = raw_end
    else:
        payload["stop_start"] = None
        payload["stop_end"] = None
    return payload


def apply_annotated_prf_sites(records: list[dict[str, Any]], gff_path: Path | None, top_k: int) -> bool:
    """Prefer explicit ribosomal-slippage CDS junctions over model peaks."""
    if gff_path is None or not gff_path.exists():
        return False

    sites_by_record = annotated_prf_sites_from_gff(gff_path)
    if not sites_by_record:
        return False

    changed = False
    for record in records:
        accession = record["accession_id"]
        sites = sites_by_record.get(accession)
        if not sites and len(records) == 1 and len(sites_by_record) == 1:
            sites = next(iter(sites_by_record.values()))
        if not sites:
            continue

        winner_strand = "-" if record.get("strand") == "-" else "+"
        matching_sites = [site for site in sites if site.get("strand") == winner_strand]
        selected_strand = winner_strand if matching_sites else str(sites[0].get("strand", "+"))
        strand_sites = matching_sites or [site for site in sites if site.get("strand") == selected_strand]
        curated = strand_sites[:top_k]
        if selected_strand != winner_strand:
            selected_view = record.get("rev" if selected_strand == "-" else "fwd")
            if isinstance(selected_view, dict):
                for key in ("cal_probs_3", "flank_minus1", "flank_plus1"):
                    if key in selected_view:
                        record[key] = selected_view[key]
        record["top"] = curated + [_empty_peak() for _ in range(max(0, top_k - len(curated)))]
        record["strand"] = "-" if selected_strand == "-" else "+"
        record["sequence_prob"] = max(float(record.get("sequence_prob") or 0), max(float(site["prob"]) for site in sites))
        changed = True

    return changed


def _empty_peak() -> dict[str, Any]:
    return {"pos": -1, "prob": float("nan"), "type": 0, "flank_minus1": float("nan"), "flank_plus1": float("nan")}


def annotated_prf_sites_from_gff(gff_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Infer curated PRF sites from split CDS rows marked as ribosomal slippage."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for line in gff_path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 9 or fields[2] != "CDS":
            continue
        attributes = _parse_gff_attributes(fields[8])
        if "ribosomal slippage" not in attributes.get("exception", "").lower():
            continue
        start = _safe_int(fields[3])
        end = _safe_int(fields[4])
        if start is None or end is None:
            continue
        strand = fields[6] if fields[6] in {"+", "-"} else "."
        product_key = (
            attributes.get("protein_id")
            or attributes.get("ID")
            or attributes.get("Name")
            or attributes.get("product")
        )
        if not product_key:
            continue
        groups.setdefault((fields[0], strand, product_key), []).append(
            {
                "seqid": fields[0],
                "start": min(start, end),
                "end": max(start, end),
                "strand": strand,
                "product": attributes.get("product", product_key),
                "protein_id": product_key,
            }
        )

    sites_by_record: dict[str, list[dict[str, Any]]] = {}
    seen: set[tuple[str, str, int, int]] = set()
    for (seqid, strand, _), segments in groups.items():
        if strand not in {"+", "-"} or len(segments) < 2:
            continue
        ordered = sorted(
            segments,
            key=lambda item: (item["start"], item["end"]),
            reverse=strand == "-",
        )
        for upstream, downstream in zip(ordered, ordered[1:]):
            if strand == "+":
                offset = int(downstream["start"]) - int(upstream["end"]) - 1
                pos = int(upstream["end"])
            else:
                offset = int(upstream["start"]) - int(downstream["end"]) - 1
                pos = int(upstream["start"])
            if offset == 0:
                continue
            shift = -1 if offset < 0 else 1
            key = (seqid, strand, pos, shift)
            if key in seen:
                continue
            seen.add(key)
            sites_by_record.setdefault(seqid, []).append(
                {
                    "pos": pos,
                    "prob": 1.0,
                    "type": shift,
                    "flank_minus1": 1.0 if shift == -1 else 0.0,
                    "flank_plus1": 1.0 if shift == 1 else 0.0,
                    "source": "gff_ribosomal_slippage",
                    "strand": strand,
                    "feature": upstream["product"],
                }
            )

    for sites in sites_by_record.values():
        sites.sort(key=lambda item: item["pos"])
    return sites_by_record


def _parse_gff_attributes(raw: str) -> dict[str, str]:
    attributes: dict[str, str] = {}
    for part in raw.split(";"):
        key, separator, value = part.partition("=")
        if not separator or not key:
            continue
        attributes[key] = unquote_plus(value)
    return attributes


def _safe_int(value: str) -> int | None:
    try:
        return int(value)
    except ValueError:
        return None


def seed_prf_products(
    fasta_path: Path,
    gff_path: Path | None,
    output_dir: Path,
    peaks_by_record: dict[str, list[dict]],
    strands_by_record: dict[str, str] | None = None,
) -> Path | None:
    """Generate initial product TSV/FASTA for top peaks when annotations are available."""
    if gff_path is None or not gff_path.exists():
        return None
    script = Path(__file__).resolve().parents[1] / "annotations" / "prf_products.py"
    products_dir = output_dir / "products"
    products_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for accession, peaks in peaks_by_record.items():
        for peak in peaks[:3]:
            try:
                shift = int(peak.get("type", 0))
            except (TypeError, ValueError):
                shift = 0
            if shift not in {-1, 1}:
                continue
            pos = peak.get("pos")
            if not pos or pos < 1:
                continue
            out_faa = products_dir / f"{accession}_{pos}_products.faa"
            out_tsv = products_dir / f"{accession}_{pos}_summary.tsv"
            cmd = [
                sys.executable,
                str(script),
                "-i",
                str(fasta_path),
                "--gff",
                str(gff_path),
                "--prf-site",
                str(pos),
                "-o",
                str(out_faa),
                "--output-tsv",
                str(out_tsv),
            ]
            if strands_by_record is not None:
                cmd += ["--strand", "-" if strands_by_record.get(accession) == "-" else "+"]
            result = subprocess.run(cmd, capture_output=True, text=True, check=False)
            summaries.append(
                {
                    "accession_id": accession,
                    "pos": pos,
                    "ok": result.returncode == 0,
                    "fasta": out_faa.name if out_faa.exists() else None,
                    "summary": out_tsv.name if out_tsv.exists() else None,
                }
            )
    path = output_dir / "prf_products_manifest.json"
    path.write_text(json.dumps({"products": summaries}, indent=2), encoding="utf-8")
    return path
