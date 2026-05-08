# Paper Dataset Workflow

## Files

<!-- - `rehydrate_viral_data.sh`
  Expands the dehydrated zip, runs `datasets rehydrate`, and normalizes the repo layout under `viral_data_all/`.
- `prepare_viral_data.py`
  Ensures the rehydrated package is shaped like this repo expects:
  `viral_data_all/ncbi_dataset/data/`
  `viral_data_all/ncbi_dataset/data_subset/`
- `create_tables.py`
  Builds the table files under `tables/`.
- `create_final_dataset.py`
  Builds `full2.csv`, `model_data_full2.csv`, and `model_data_full_string2.csv`. -->


## Expected environment

Use the repo environment:

```bash
conda env create -f environment.yml
conda activate py312_PRForm
```

The workflow depends on packages already listed in `environment.yml`, especially:

- `datasets`
- `pandas`
- `biopython`
- `bcbio-gff`
- `ete3`
- `mmseqs2`

## Step 1: Download the dehydrated package

Run the download command you referenced:

```bash
datasets download genome taxon 10239 --dehydrated --include genome,gff3,cds,protein --filename viral_all_dehydrated.zip
```

## Step 2: Rehydrate into `viral_data_all`

Run:

```bash
bash scripts_paper/rehydrate_viral_data.sh viral_all_dehydrated.zip viral_data
```

## Step 3: Build the table files

Run:

```bash
python scripts_paper/create_tables.py --table all
```

This creates the required files in `tables/`, including:

- `assembly_data_report.csv`
- `accession_record_table.csv`
- `gff_parsed.csv`
- `mol_type_parsed.csv`
- `CLEAN_gff2.csv`

MMseqs2 outputs are written to `clustering_results/`, including:

- `clustering_results/clusterRes_cluster.tsv`
- `clustering_results/mmseqs_db*`
- `clustering_results/clusterRes*`
- `clustering_results/tmp_mmseqs/`

Notes:

- `gff_parsed.csv` scans the GFF files and can take a long time.
- the MMseqs2 clustering step can also be expensive.

If you want to build the files separately instead of running `--table all`, use these substeps:

### Step 3a: Build the assembly metadata tables

Create `assembly_data_report.csv`:

```bash
python scripts_paper/create_tables.py --table assembly_data_report
```

Create `accession_record_table.csv`:

```bash
python scripts_paper/create_tables.py --table accession_record_table
```

### Step 3b: Build the GFF-derived tables

Create `gff_parsed.csv`:

```bash
python scripts_paper/create_tables.py --table gff_parsed
```

Create `mol_type_parsed.csv`:

```bash
python scripts_paper/create_tables.py --table mol_type_parsed
```

Create `CLEAN_gff2.csv`:

```bash
python scripts_paper/create_tables.py --table clean_gff2
```

### Step 3c: Build the MMseqs2 clustering output

Create `clustering_results/clusterRes_cluster.tsv`:

```bash
python scripts_paper/create_tables.py --table cluster_res_cluster
```

## Step 4: Build the final dataset

Run:

```bash
python scripts_paper/create_final_dataset.py --target all
```

This creates:

- `full2.csv`
- `model_data_full2.csv`
- `model_data_full_string2.csv`

`model_data_full_string2.csv` is the final sequence-enriched dataset.

## Optional: Build only the final sequence-enriched CSV

If `full2.csv` and `model_data_full2.csv` already exist, you can just run:

```bash
python scripts_paper/create_final_dataset.py --target model_data_full_string2
```

## Notes on script references

These paper scripts were based on the logic currently spread across:

- `scripts/TABLE_parse_catalog.ipynb`
- `scripts/TABLE_parse_assembly_report.ipynb`
- `scripts/TABLE_extract_assembly_records.ipynb`
- `scripts/TABLE_parse_gff_slippage.ipynb`
- `scripts/TABLE_parse_gff_moltype.ipynb`
- `scripts/TABLE_mmseqs.ipynb`
- `scripts/dataset_creation2.ipynb`
- `scripts/extract_nucleotide.py`

The goal here is to make that workflow runnable without reopening the notebooks.
