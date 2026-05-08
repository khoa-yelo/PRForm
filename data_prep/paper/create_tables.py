from __future__ import annotations

import argparse
import ast
import csv
import gc
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_PAPER_DIR = REPO_ROOT / "scripts_paper"
TABLES_DIR = REPO_ROOT / "tables"
VIRAL_DATA_DIR = REPO_ROOT / "viral_data_all" / "ncbi_dataset"
DATA_DIR = VIRAL_DATA_DIR / "data"
DATA_SUBSET_DIR = VIRAL_DATA_DIR / "data_subset"
GFF_RESULTS_DIR = REPO_ROOT / "gff_results"
CLUSTERING_RESULTS_DIR = REPO_ROOT / "clustering_results"
CLUSTER_TSV_PATH = CLUSTERING_RESULTS_DIR / "clusterRes_cluster.tsv"
TABLE_CLUSTER_TSV_PATH = TABLES_DIR / "clusterRes_cluster.tsv"


def _import_pandas():
    import pandas as pd

    return pd


def _import_gff():
    from BCBio import GFF

    return GFF


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _script_relative(path: Path) -> str:
    return os.path.relpath(path, start=SCRIPTS_PAPER_DIR).replace(os.sep, "/")


def _coerce_strand(value: Any) -> Any:
    if value in {1, -1, 0}:
        return value
    if value == "+":
        return 1
    if value == "-":
        return -1
    if value in {".", "?", None}:
        return 0
    return value


def _load_existing_or_build(path: Path, builder) -> Path:
    if not path.exists():
        builder()
    return path


def _checkpoint_files(checkpoint_dir: Path) -> list[Path]:
    return sorted(checkpoint_dir.glob("checkpoint_*.csv"))


def _clear_checkpoints(checkpoint_dir: Path) -> None:
    for checkpoint_path in _checkpoint_files(checkpoint_dir):
        checkpoint_path.unlink()


def _flush_checkpoint(rows: list[dict[str, Any]], checkpoint_dir: Path, checkpoint_count: int) -> int:
    if not rows:
        return checkpoint_count
    pd = _import_pandas()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"checkpoint_{checkpoint_count}.csv"
    pd.DataFrame(rows).to_csv(checkpoint_path, index=False)
    rows.clear()
    gc.collect()
    return checkpoint_count + 1


def _merge_checkpoints(
    checkpoint_dir: Path,
    dedupe_subset: Sequence[str],
    empty_columns: Sequence[str],
):
    pd = _import_pandas()
    checkpoint_paths = _checkpoint_files(checkpoint_dir)
    if not checkpoint_paths:
        return pd.DataFrame(columns=list(empty_columns))
    df = pd.concat((pd.read_csv(path) for path in checkpoint_paths), ignore_index=True)
    return df.drop_duplicates(subset=list(dedupe_subset))


def _find_gff_files(data_dir: Path) -> list[Path]:
    return sorted(path for path in data_dir.rglob("genomic.gff") if path.is_file())


def _find_genomic_fna_files(data_dir: Path) -> list[Path]:
    files: list[Path] = []
    for path in data_dir.rglob("*_genomic.fna"):
        name = path.name.lower()
        if name.startswith(("cds_", "rna_", "protein_")):
            continue
        files.append(path)
    return sorted(files)


def _search_features_recursive(features: Iterable[Any], search_term: str, record_id: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for feature in features:
        match = search_term in str(feature.type).lower()
        if not match:
            for values in feature.qualifiers.values():
                for value in values:
                    if search_term in str(value).lower():
                        match = True
                        break
                if match:
                    break

        if match:
            results.append(
                {
                    "record_id": record_id,
                    "type": feature.type,
                    "start": int(feature.location.start) + 1,
                    "end": int(feature.location.end),
                    "strand": feature.location.strand,
                    "qualifiers": feature.qualifiers,
                }
            )

        children = getattr(feature, "sub_features", None) or getattr(feature, "features", None) or []
        if children:
            results.extend(_search_features_recursive(children, search_term, record_id))
    return results


def _fallback_parse_gff(gff_file: Path, search_terms: Sequence[str]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    with gff_file.open() as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue

            seqid, source, feature_type, start, end, score, strand, phase, attributes = parts
            line_lower = f"{feature_type}\t{attributes}".lower()
            for search_term in search_terms:
                if search_term not in line_lower:
                    continue

                qualifiers: dict[str, list[str]] = {}
                for attribute in attributes.split(";"):
                    if "=" not in attribute:
                        continue
                    key, value = attribute.split("=", 1)
                    qualifiers[key] = [value]

                results.append(
                    {
                        "record_id": seqid,
                        "type": feature_type,
                        "start": int(start) - 1,
                        "end": int(end),
                        "strand": _coerce_strand(strand),
                        "qualifiers": qualifiers,
                        "search_term": search_term,
                        "source_file": _script_relative(gff_file),
                    }
                )
                break
    return results


def _extract_mol_type(gff_file: Path) -> list[dict[str, Any]]:
    GFF = _import_gff()
    accession = gff_file.parent.name
    results: list[dict[str, Any]] = []

    try:
        with gff_file.open() as handle:
            for record in GFF.parse(handle):
                for feature in record.features:
                    if feature.type != "region":
                        continue
                    mol_type = feature.qualifiers.get("mol_type", [None])[0]
                    results.append(
                        {
                            "record_id": record.id,
                            "accession": accession,
                            "region_mol_type": mol_type,
                            "region_strand": feature.location.strand,
                            "source_file": _script_relative(gff_file),
                        }
                    )
    except Exception:
        results.extend(_extract_mol_type_raw(gff_file))

    return results


def _extract_mol_type_raw(gff_file: Path) -> list[dict[str, Any]]:
    accession = gff_file.parent.name
    results: list[dict[str, Any]] = []
    with gff_file.open() as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "region":
                continue

            record_id = parts[0]
            strand = parts[6] if len(parts) > 6 else "."
            mol_type = None
            for attribute in parts[8].split(";"):
                if attribute.startswith("mol_type="):
                    mol_type = attribute.split("=", 1)[1]
                    break

            results.append(
                {
                    "record_id": record_id,
                    "accession": accession,
                    "region_mol_type": mol_type,
                    "region_strand": _coerce_strand(strand),
                    "source_file": _script_relative(gff_file),
                }
            )
    return results


def _build_mol_type_base(
    data_dir: Path = DATA_SUBSET_DIR,
    checkpoint_dir: Path = GFF_RESULTS_DIR / "mol_type_checkpoints",
    force_reparse: bool = False,
):
    pd = _import_pandas()
    gff_files = _find_gff_files(data_dir)
    if force_reparse:
        _clear_checkpoints(checkpoint_dir)
    if force_reparse or not _checkpoint_files(checkpoint_dir):
        all_matches: list[dict[str, Any]] = []
        checkpoint_count = 0
        for index, gff_file in enumerate(gff_files, start=1):
            all_matches.extend(_extract_mol_type(gff_file))
            if index % 10000 == 0:
                checkpoint_count = _flush_checkpoint(all_matches, checkpoint_dir, checkpoint_count)
        _flush_checkpoint(all_matches, checkpoint_dir, checkpoint_count)

    df = _merge_checkpoints(
        checkpoint_dir=checkpoint_dir,
        dedupe_subset=["record_id", "accession", "region_mol_type", "source_file"],
        empty_columns=["record_id", "accession", "region_mol_type", "region_strand", "source_file"],
    )
    if df.empty:
        return df

    df = (
        df.groupby(["record_id", "accession"], as_index=False)
        .agg(region_mol_type=("region_mol_type", "first"), region_strand=("region_strand", "first"))
        .dropna(subset=["region_mol_type"])
    )
    return df


def _load_gff_parsed_df(gff_parsed_path: Path):
    pd = _import_pandas()
    df = pd.read_csv(gff_parsed_path)
    df["qualifiers"] = df["qualifiers"].apply(lambda value: ast.literal_eval(value) if isinstance(value, str) else value)
    df["exception"] = df["qualifiers"].apply(
        lambda value: value.get("exception", [None])[0] if isinstance(value, dict) else None
    )
    return df


def _build_clean_gff_base(gff_parsed_path: Path = TABLES_DIR / "gff_parsed.csv"):
    pd = _import_pandas()
    gff_parsed_path = _load_existing_or_build(gff_parsed_path, create_gff_parsed)
    gff_parsed = _load_gff_parsed_df(gff_parsed_path)
    gff_parsed = gff_parsed[gff_parsed["exception"].str.contains("ibosom", case=False, na=False)]

    counts = gff_parsed["record_id"].value_counts()
    keep_ids = counts[counts == 2].index
    gff_clean = gff_parsed[gff_parsed["record_id"].isin(keep_ids)]
    gff_clean = gff_clean[gff_clean["type"] == "CDS"]

    if gff_clean.empty:
        return pd.DataFrame(
            columns=[
                "record_id",
                "strand",
                "source_file",
                "search_term",
                "type",
                "n_segments",
                "qualifiers",
                "exception",
                "start1",
                "end1",
                "start2",
                "end2",
            ]
        )

    grouped = (
        gff_clean.groupby(["record_id", "strand", "source_file", "search_term"], as_index=False)
        .agg(
            type=("type", "first"),
            section1=("start", list),
            section2=("end", list),
            n_segments=("start", "count"),
            qualifiers=("qualifiers", "first"),
            exception=("exception", "first"),
        )
    )

    grouped["start1"] = grouped["section1"].apply(lambda value: value[0] if len(value) > 0 else None)
    grouped["end1"] = grouped["section2"].apply(lambda value: value[0] if len(value) > 0 else None)
    grouped["start2"] = grouped["section1"].apply(lambda value: value[1] if len(value) > 1 else None)
    grouped["end2"] = grouped["section2"].apply(lambda value: value[1] if len(value) > 1 else None)
    return grouped.drop(columns=["section1", "section2"])


def create_dataset_catalog(
    input_path: Path = DATA_DIR / "dataset_catalog.json",
    output_path: Path = TABLES_DIR / "dataset_catalog.csv",
) -> Path:
    _ensure_parent(output_path)
    with input_path.open() as handle:
        data = json.load(handle)

    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["accession", "file_path", "file_type", "size_bytes"])
        for assembly in data.get("assemblies", []):
            accession = assembly.get("accession")
            for file_info in assembly.get("files", []):
                writer.writerow(
                    [
                        accession,
                        file_info.get("filePath"),
                        file_info.get("fileType"),
                        file_info.get("uncompressedLengthBytes"),
                    ]
                )
    return output_path


def create_assembly_data_report(
    input_path: Path = DATA_DIR / "assembly_data_report.jsonl",
    output_path: Path = TABLES_DIR / "assembly_data_report.csv",
) -> Path:
    _ensure_parent(output_path)
    with input_path.open() as f_in, output_path.open("w", newline="") as f_out:
        writer = csv.writer(f_out)
        writer.writerow(
            [
                "accession",
                "assembly_level",
                "assembly_name",
                "submitter",
                "total_sequence_length",
                "gc_percent",
                "taxid",
                "organism_name",
                "release_date",
            ]
        )

        for line in f_in:
            data = json.loads(line)
            info = data.get("assemblyInfo", {})
            stats = data.get("assemblyStats", {})
            organism = data.get("organism", {})
            writer.writerow(
                [
                    data.get("accession", ""),
                    info.get("assemblyLevel", ""),
                    info.get("assemblyName", ""),
                    info.get("submitter", ""),
                    stats.get("totalSequenceLength", ""),
                    stats.get("gcPercent", ""),
                    organism.get("taxId", ""),
                    organism.get("organismName", ""),
                    info.get("releaseDate", ""),
                ]
            )
    return output_path


def create_accession_record_table(
    input_path: Path = TABLES_DIR / "assembly_data_report.csv",
    output_path: Path = TABLES_DIR / "accession_record_table.csv",
    dataset_dirs: Sequence[Path] = (DATA_SUBSET_DIR, DATA_DIR),
    skip_empty: bool = False,
) -> Path:
    pd = _import_pandas()
    input_path = _load_existing_or_build(input_path, create_assembly_data_report)
    df = pd.read_csv(input_path)
    if "accession" not in df.columns:
        raise ValueError("Input CSV must contain an 'accession' column.")

    def extract_record_ids_from_fasta(fasta_path: Path) -> list[str]:
        records: list[str] = []
        with fasta_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.startswith(">"):
                    records.append(line.strip()[1:].split(maxsplit=1)[0])
        return records

    records_data: list[dict[str, Any]] = []
    accessions = df["accession"].dropna().astype(str).unique().tolist()

    for accession in accessions:
        accession_dir = next(
            (
                base_dir / accession
                for base_dir in dataset_dirs
                if (base_dir / accession).exists() and (base_dir / accession).is_dir()
            ),
            None,
        )

        if accession_dir is None:
            if not skip_empty:
                records_data.append({"accession": accession, "record_id": pd.NA})
            continue

        genomic_files = [
            path
            for path in accession_dir.glob("*.fna")
            if not path.name.startswith(("cds_", "rna_", "protein_"))
        ]

        records: list[str] = []
        for fasta_path in genomic_files:
            records.extend(extract_record_ids_from_fasta(fasta_path))

        unique_records = list(dict.fromkeys(records))
        if unique_records:
            for record_id in unique_records:
                records_data.append({"accession": accession, "record_id": record_id})
        elif not skip_empty:
            records_data.append({"accession": accession, "record_id": pd.NA})

    _ensure_parent(output_path)
    pd.DataFrame(records_data).to_csv(output_path, index=False)
    return output_path


def create_gff_parsed(
    output_path: Path = TABLES_DIR / "gff_parsed.csv",
    data_dir: Path = DATA_SUBSET_DIR,
    checkpoint_dir: Path = GFF_RESULTS_DIR / "gff_checkpoints",
    search_terms: Sequence[str] = ("slip",),
) -> Path:
    pd = _import_pandas()
    GFF = _import_gff()
    gff_files = _find_gff_files(data_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    _clear_checkpoints(checkpoint_dir)

    all_matches: list[dict[str, Any]] = []
    checkpoint_count = 0

    for index, gff_file in enumerate(gff_files, start=1):
        try:
            with gff_file.open() as handle:
                for record in GFF.parse(handle):
                    for search_term in search_terms:
                        matches = _search_features_recursive(record.features, search_term, record.id)
                        for match in matches:
                            match["search_term"] = search_term
                            match["source_file"] = _script_relative(gff_file)
                        all_matches.extend(matches)
        except Exception:
            all_matches.extend(_fallback_parse_gff(gff_file, search_terms))

        if index % 10000 == 0:
            checkpoint_count = _flush_checkpoint(all_matches, checkpoint_dir, checkpoint_count)

    _flush_checkpoint(all_matches, checkpoint_dir, checkpoint_count)

    df = _merge_checkpoints(
        checkpoint_dir=checkpoint_dir,
        dedupe_subset=["record_id", "type", "start", "end", "strand"],
        empty_columns=["record_id", "type", "start", "end", "strand", "qualifiers", "search_term", "source_file"],
    )
    _ensure_parent(output_path)
    df.to_csv(output_path, index=False)
    return output_path


def create_mol_type_parsed(output_path: Path = TABLES_DIR / "mol_type_parsed.csv") -> Path:
    df = _build_mol_type_base(force_reparse=True)
    slim_df = df[["record_id", "accession", "region_mol_type"]].rename(columns={"accession": "accession_id"})
    _ensure_parent(output_path)
    slim_df.to_csv(output_path, index=False)
    return output_path


def create_clean_gff(output_path: Path = TABLES_DIR / "CLEAN_gff.csv") -> Path:
    df = _build_clean_gff_base()
    if not df.empty:
        df["slippage_site"] = df.apply(
            lambda row: min(row["end2"], row["start1"]) if row["strand"] == -1 else min(row["end1"], row["start2"]),
            axis=1,
        )
        df["slippage_direction"] = df.apply(
            lambda row: row["start1"] - row["end2"] if row["strand"] == -1 else row["start2"] - row["end1"],
            axis=1,
        )
    _ensure_parent(output_path)
    df.to_csv(output_path, index=False)
    return output_path


def create_clean2_gff(output_path: Path = TABLES_DIR / "CLEAN2_gff.csv") -> Path:
    df = _build_clean_gff_base()
    if not df.empty:
        df["slippage_site"] = df["end1"]
        df["slippage_direction"] = df["start2"] - df["end1"] - 1
    _ensure_parent(output_path)
    df.to_csv(output_path, index=False)
    return output_path


def create_clean_gff2(output_path: Path = TABLES_DIR / "CLEAN_gff2.csv") -> Path:
    df = _build_clean_gff_base()
    if not df.empty:
        mask = df["strand"] == -1
        df.loc[mask, ["start1", "end1", "start2", "end2"]] = df.loc[
            mask, ["start2", "end2", "start1", "end1"]
        ].to_numpy()
        df["slippage_direction"] = df.apply(lambda row: row["start2"] - row["end1"] - 1, axis=1)
        df["slippage_site"] = df["end1"]
    _ensure_parent(output_path)
    df.to_csv(output_path, index=False)
    return output_path


def create_cluster_res_cluster(
    output_path: Path = CLUSTER_TSV_PATH,
    data_dir: Path = DATA_SUBSET_DIR,
    clustering_dir: Path = CLUSTERING_RESULTS_DIR,
    min_seq_id: float = 0.95,
    coverage: float = 0.95,
    threads: int = 8,
) -> Path:
    fasta_files = _find_genomic_fna_files(data_dir)
    if not fasta_files:
        raise FileNotFoundError(f"No genomic FASTA files found under {data_dir}")

    clustering_dir.mkdir(parents=True, exist_ok=True)
    db_path = clustering_dir / "mmseqs_db"
    cluster_db = clustering_dir / "clusterRes"
    tmp_dir = clustering_dir / "tmp_mmseqs"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cluster_tsv = clustering_dir / "clusterRes_cluster.tsv"

    createdb_cmd = ["mmseqs", "createdb", "stdin", str(db_path)]
    with subprocess.Popen(createdb_cmd, stdin=subprocess.PIPE) as process:
        if process.stdin is None:
            raise RuntimeError("Failed to open stdin for mmseqs createdb.")
        for fasta_path in fasta_files:
            with fasta_path.open("rb") as handle:
                shutil.copyfileobj(handle, process.stdin)
        process.stdin.close()
        returncode = process.wait()
        if returncode != 0:
            raise subprocess.CalledProcessError(returncode, createdb_cmd)

    subprocess.run(
        [
            "mmseqs",
            "linclust",
            str(db_path),
            str(cluster_db),
            str(tmp_dir),
            "--min-seq-id",
            str(min_seq_id),
            "-c",
            str(coverage),
            "--cov-mode",
            "1",
            "--threads",
            str(threads),
        ],
        check=True,
    )

    subprocess.run(
        [
            "mmseqs",
            "createtsv",
            str(db_path),
            str(db_path),
            str(cluster_db),
            str(cluster_tsv),
        ],
        check=True,
    )

    _ensure_parent(output_path)
    if cluster_tsv != output_path:
        shutil.copy2(cluster_tsv, output_path)

    _ensure_parent(TABLE_CLUSTER_TSV_PATH)
    if cluster_tsv != TABLE_CLUSTER_TSV_PATH:
        shutil.copy2(cluster_tsv, TABLE_CLUSTER_TSV_PATH)
    return output_path


def create_combined(output_path: Path = TABLES_DIR / "combined.csv") -> Path:
    pd = _import_pandas()
    clean_path = _load_existing_or_build(TABLES_DIR / "CLEAN_gff.csv", create_clean_gff)
    assembly_path = _load_existing_or_build(TABLES_DIR / "assembly_data_report.csv", create_assembly_data_report)
    cluster_path = _load_existing_or_build(CLUSTER_TSV_PATH, create_cluster_res_cluster)

    clean_df = pd.read_csv(clean_path)
    cluster_df = pd.read_csv(cluster_path, sep="\t", names=["cluster", "ID"])
    assembly_df = pd.read_csv(assembly_path)
    mol_type_df = _build_mol_type_base()

    combined = clean_df.merge(cluster_df, left_on="record_id", right_on="ID", how="left").drop(columns=["ID"])
    combined = combined.merge(mol_type_df, on="record_id", how="left")
    combined = combined.merge(assembly_df, on="accession", how="left")

    _ensure_parent(output_path)
    combined.to_csv(output_path, index=False)
    return output_path


TABLE_BUILDERS = {
    "dataset_catalog": create_dataset_catalog,
    "assembly_data_report": create_assembly_data_report,
    "accession_record_table": create_accession_record_table,
    "gff_parsed": create_gff_parsed,
    "mol_type_parsed": create_mol_type_parsed,
    "clean_gff": create_clean_gff,
    "clean2_gff": create_clean2_gff,
    "clean_gff2": create_clean_gff2,
    "cluster_res_cluster": create_cluster_res_cluster,
    "combined": create_combined,
}

TABLE_BUILD_ORDER = [
    "dataset_catalog",
    "assembly_data_report",
    "accession_record_table",
    "gff_parsed",
    "mol_type_parsed",
    "clean_gff",
    "clean2_gff",
    "clean_gff2",
    "cluster_res_cluster",
    "combined",
]


def create_all_tables() -> None:
    for table_name in TABLE_BUILD_ORDER:
        TABLE_BUILDERS[table_name]()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the table files used by the paper workflow.")
    parser.add_argument(
        "--table",
        choices=["all", *TABLE_BUILD_ORDER],
        default="all",
        help="Create one table or the full table set.",
    )
    args = parser.parse_args()

    if args.table == "all":
        create_all_tables()
        return

    TABLE_BUILDERS[args.table]()


if __name__ == "__main__":
    main()
