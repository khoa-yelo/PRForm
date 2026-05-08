from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import pandas as pd
from Bio import SeqIO
from ete3 import NCBITaxa

from create_tables import (
    CLUSTER_TSV_PATH,
    DATA_DIR,
    DATA_SUBSET_DIR,
    REPO_ROOT,
    SCRIPTS_PAPER_DIR,
    TABLES_DIR,
    create_accession_record_table,
    create_assembly_data_report,
    create_clean_gff2,
    create_cluster_res_cluster,
)


FULL2_PATH = REPO_ROOT / "full2.csv"
MODEL_DATA_FULL2_PATH = REPO_ROOT / "model_data_full2.csv"
MODEL_DATA_FULL_STRING2_PATH = REPO_ROOT / "model_data_full_string2.csv"


def _drop_unnamed_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[:, ~df.columns.str.startswith("Unnamed")].copy()


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _ensure_table_dependencies() -> None:
    dependencies = [
        (TABLES_DIR / "assembly_data_report.csv", create_assembly_data_report),
        (TABLES_DIR / "accession_record_table.csv", create_accession_record_table),
        (TABLES_DIR / "CLEAN_gff2.csv", create_clean_gff2),
        (CLUSTER_TSV_PATH, create_cluster_res_cluster),
    ]
    for path, builder in dependencies:
        if not path.exists():
            builder()


def find_genomic_path(accession: str) -> str | None:
    search_dirs = [DATA_SUBSET_DIR, DATA_DIR]
    for base_dir in search_dirs:
        accession_dir = base_dir / accession
        if not accession_dir.is_dir():
            continue

        genomic_files = [
            path
            for path in accession_dir.glob("*.fna")
            if path.name.endswith("_genomic.fna")
            and not path.name.lower().startswith(("cds_", "rna_", "protein_"))
        ]
        if genomic_files:
            path = genomic_files[0]
            return os.path.relpath(path, start=SCRIPTS_PAPER_DIR).replace(os.sep, "/")
    return None


class TaxonomyLookup:
    def __init__(self) -> None:
        self.ncbi = NCBITaxa()
        self.cache: dict[int, tuple[Any, Any, Any, Any]] = {}

    def species_and_genus(self, taxid: Any) -> tuple[Any, Any, Any, Any]:
        if pd.isna(taxid):
            return None, None, None, None

        try:
            taxid_int = int(taxid)
        except (TypeError, ValueError):
            return None, None, None, None

        if taxid_int in self.cache:
            return self.cache[taxid_int]

        try:
            lineage_taxids = self.ncbi.get_lineage(taxid_int)
            taxid_to_rank = self.ncbi.get_rank(lineage_taxids)
            taxid_to_name = self.ncbi.get_taxid_translator(lineage_taxids)

            rank_to_taxid: dict[str, int] = {}
            rank_to_name: dict[str, str] = {}
            for lineage_taxid in lineage_taxids:
                rank = taxid_to_rank.get(lineage_taxid)
                if rank and rank != "no rank":
                    rank_to_taxid[rank] = lineage_taxid
                    rank_to_name[rank] = taxid_to_name[lineage_taxid]

            result = (
                rank_to_name.get("species"),
                rank_to_name.get("genus"),
                rank_to_taxid.get("species"),
                rank_to_taxid.get("genus"),
            )
        except Exception:
            result = (None, None, None, None)

        self.cache[taxid_int] = result
        return result


def create_full2(output_path: Path = FULL2_PATH) -> Path:
    _ensure_table_dependencies()

    cluster = pd.read_csv(CLUSTER_TSV_PATH, sep="\t", names=["cluster", "ID"])
    accession_record = pd.read_csv(TABLES_DIR / "accession_record_table.csv")
    gff_collapsed = _drop_unnamed_columns(pd.read_csv(TABLES_DIR / "CLEAN_gff2.csv"))

    full = cluster.merge(accession_record, how="left", left_on="ID", right_on="record_id").drop(columns=["ID"])
    full = full.merge(gff_collapsed, how="left", on="record_id").drop(
        columns=[
            "source_file",
            "search_term",
            "type",
            "qualifiers",
            "exception",
            "n_segments",
            "start1",
            "end1",
            "start2",
            "end2",
        ],
        errors="ignore",
    )

    _ensure_parent(output_path)
    full.to_csv(output_path, index=False)
    return output_path


def build_assembly_enrichment() -> pd.DataFrame:
    _ensure_table_dependencies()

    assembly = pd.read_csv(TABLES_DIR / "assembly_data_report.csv")
    assembly = _drop_unnamed_columns(assembly)
    assembly["fna_path"] = assembly["accession"].apply(find_genomic_path)

    taxonomy = TaxonomyLookup()
    assembly[["species", "genus", "species_id", "genus_id"]] = assembly["taxid"].apply(
        lambda value: pd.Series(taxonomy.species_and_genus(value))
    )
    return assembly


def create_model_data_full2(
    full2_path: Path = FULL2_PATH,
    output_path: Path = MODEL_DATA_FULL2_PATH,
) -> Path:
    if not full2_path.exists():
        create_full2(full2_path)

    full = _drop_unnamed_columns(pd.read_csv(full2_path))
    assembly = build_assembly_enrichment()

    full = full.merge(assembly, how="left", on="accession").drop(
        columns=[
            "assembly_level",
            "assembly_name",
            "submitter",
            "organism_name",
            "release_date",
        ],
        errors="ignore",
    )

    model_data_full = full[
        [
            "accession",
            "record_id",
            "cluster",
            "slippage_site",
            "slippage_direction",
            "strand",
            "fna_path",
            "species_id",
            "genus_id",
            "species",
            "genus",
        ]
    ].copy()

    model_data_full.columns = [
        "accession_id",
        "record_id",
        "cluster_id",
        "prf_position",
        "prf_direction",
        "strand",
        "fna_path",
        "species_taxid",
        "genus_taxid",
        "species_name",
        "genus_name",
    ]

    _ensure_parent(output_path)
    model_data_full.to_csv(output_path, index=False)
    return output_path


def load_fasta_sequences(fna_path: Path) -> dict[str, str]:
    sequences: dict[str, str] = {}
    try:
        for record in SeqIO.parse(fna_path, "fasta"):
            sequences[record.id] = str(record.seq)
    except Exception as exc:
        print(f"Warning: could not parse {fna_path}: {exc}")
    return sequences


def extract_nucleotides(df: pd.DataFrame, base_dir: Path = SCRIPTS_PAPER_DIR) -> pd.DataFrame:
    fasta_cache: dict[Path, dict[str, str]] = {}
    sequences: list[str | None] = []

    for index, row in enumerate(df.itertuples(index=False), start=1):
        fna_path = getattr(row, "fna_path")
        record_id = getattr(row, "record_id")

        if pd.isna(fna_path):
            sequences.append(None)
            continue

        resolved_path = Path(os.path.normpath(os.path.join(base_dir, str(fna_path))))
        if resolved_path not in fasta_cache:
            fasta_cache[resolved_path] = load_fasta_sequences(resolved_path)

        sequences.append(fasta_cache[resolved_path].get(record_id))

        if index % 10000 == 0:
            print(f"Processed {index}/{len(df)} rows...")

    out = df.copy()
    out["sequence"] = sequences
    return out


def create_model_data_full_string2(
    model_data_full2_path: Path = MODEL_DATA_FULL2_PATH,
    output_path: Path = MODEL_DATA_FULL_STRING2_PATH,
) -> Path:
    if not model_data_full2_path.exists():
        create_model_data_full2(output_path=model_data_full2_path)

    model_data_full = _drop_unnamed_columns(pd.read_csv(model_data_full2_path))
    model_data_full_string = extract_nucleotides(model_data_full)

    _ensure_parent(output_path)
    model_data_full_string.to_csv(output_path, index=False)
    return output_path


TARGET_BUILDERS = {
    "full2": create_full2,
    "model_data_full2": create_model_data_full2,
    "model_data_full_string2": create_model_data_full_string2,
    "all": lambda: (
        create_full2(),
        create_model_data_full2(),
        create_model_data_full_string2(),
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build full2.csv, model_data_full2.csv, and model_data_full_string2.csv."
    )
    parser.add_argument(
        "--target",
        choices=["all", "full2", "model_data_full2", "model_data_full_string2"],
        default="all",
        help="Choose which output to build.",
    )
    args = parser.parse_args()

    TARGET_BUILDERS[args.target]()


if __name__ == "__main__":
    main()
