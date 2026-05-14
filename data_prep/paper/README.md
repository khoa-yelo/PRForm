# Paper Dataset Workflow

## Files

<!-- - `rehydrate_viral_data.sh`
  Expands the dehydrated zip, runs `datasets rehydrate`, and normalizes the repo layout under `data/viral_data_all/`.
- `prepare_viral_data.py`
  Ensures the rehydrated package is shaped like this repo expects:
  `data/viral_data_all/ncbi_dataset/data/`
  `data/viral_data_all/ncbi_dataset/data_subset/`
- `create_tables.py`
  Builds the table files under `data/tables/`.
- `create_final_dataset.py`
  Builds `data/tables/model_data_full.csv` and `data/tables/model_data_full_string.csv`. -->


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

## Step 2: Rehydrate into `data/viral_data_all`

Run:

```bash
bash data_prep/paper/rehydrate_viral_data.sh viral_all_dehydrated.zip data/viral_data_all
```

## Step 3: Build the table files

Run:

```bash
python data_prep/paper/create_tables.py --table all
```

This creates the required files in `tables/`, including:

- `assembly_data_report.csv`
- `accession_record_table.csv`
- `dataset_catalog.csv`
- `gff_parsed.csv`
- `mol_type_parsed.csv`
- `gff_slippage.csv`
- `clusterRes_cluster.tsv`

MMseqs2 outputs are written to `clustering_results/`, and the final TSV is also copied to `data/tables/`:

- `clustering_results/clusterRes_cluster.tsv`
- `data/tables/clusterRes_cluster.tsv`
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
python data_prep/paper/create_tables.py --table assembly_data_report
```

Create `accession_record_table.csv`:

```bash
python data_prep/paper/create_tables.py --table accession_record_table
```

Create `dataset_catalog.csv`:

```bash
python data_prep/paper/create_tables.py --table dataset_catalog
```

### Step 3b: Build the GFF-derived tables

Create `gff_parsed.csv`:

```bash
python data_prep/paper/create_tables.py --table gff_parsed
```

Create `mol_type_parsed.csv`:

```bash
python data_prep/paper/create_tables.py --table mol_type_parsed
```

Create `gff_slippage.csv`:

```bash
python data_prep/paper/create_tables.py --table gff_slippage
```

### Step 3c: Build the MMseqs2 clustering output

Create `clusterRes_cluster.tsv`:

```bash
python data_prep/paper/create_tables.py --table cluster_res_cluster
```

If `clusterRes_cluster.tsv` already exists in `clustering_results/` or `data/tables/`, the script reuses it instead of rerunning MMseqs2.

## Step 4: Build the final dataset

Run:

```bash
python data_prep/paper/create_final_dataset.py
```

This creates:

- `data/tables/model_data_full.csv`

## Optional: Build the final dataset with sequence strings

Run:

```bash
python data_prep/paper/create_final_dataset.py --include-string
```

This creates:

- `data/tables/model_data_full_string.csv`

You can also override the output path explicitly:

```bash
python data_prep/paper/create_final_dataset.py --include-string --output data/tables/custom_model_data_full_string.csv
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
