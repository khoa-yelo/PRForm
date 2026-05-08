# PRForm

Deep-learning discovery of programmed ribosomal frameshift (PRF) sites in
viral genomes.

`prform` scores every nucleotide in an RNA / viral genome sequence for the
probability of a -1 or +1 frameshift event. The model is a 1D residual
network with a 10 kb receptive field, trained on ~50,000 deduplicated NCBI
viral genomes (Feb 2026). The trained checkpoint and calibrator are
bundled with the package — no separate download required.

This repo contains:

| path | what it is |
| --- | --- |
| `prform_pkg/` | the installable Python package (CLI + API + bundled model) |
| `data_prep/`, `notebooks/`, `research/` | training data preparation, exploration, and figures |
| `annotations/`, `recode/`, `tests/` | supporting utilities and dataset-level tests |
| `training_data/` | training data templates and metadata |

## Install

From PyPI:

```bash
pip install prform
```

From bioconda:

```bash
conda install -c bioconda prform
```

From source:

```bash
git clone https://github.com/khoa-yelo/PRForm.git
cd PRForm/prform_pkg
pip install -e .[dev]
```

## Quick start

```bash
# 1. copy bundled example FASTAs into your working directory
prform download-examples ./prform_examples

# 2. run a prediction (positive: should peak near the labeled site)
prform predict prform_examples/plus1_PRF/influenza_pax.fasta \
    --outdir prform_test/plus1

# 3. inspect the output
cat prform_test/plus1/predictions.csv
```

Each `predict` run writes two files into `--outdir`:

- `predictions.csv` — one row per FASTA record (sequence-level probability
  and top-k predicted peaks with their frameshift type and position).
- `predictions.h5` — full per-nucleotide calibrated probability tracks
  (`no_PRF_prob`, `minus1_PRF_prob`, `plus1_PRF_prob`, plus flank-tolerant
  signals), one HDF5 group per FASTA record.

See [`prform_pkg/README.md`](prform_pkg/README.md) for the full output
schema and Python API reference.

## Test the install

The bundled examples are organised by labeled frameshift class:

```
prform_examples/
    plus1_PRF/    influenza_pax.fasta
    minus1_PRF/   coronavirus_khosta2.fasta, phage_tyson.fasta
    no_PRF/       monkeypox, ledantevirus, nanovirus, ourmiavirus, orbivirus
```

Run a positive and a negative to sanity-check the install:

```bash
prform predict prform_examples/minus1_PRF/coronavirus_khosta2.fasta \
    --outdir prform_test/minus1     # expect a peak near pos 13248, top1_type == -1

prform predict prform_examples/no_PRF/nanovirus.fasta \
    --outdir prform_test/no_prf     # expect sequence_prob close to 0
```

Each labeled-positive FASTA header carries its expected PRF position for
direct comparison with `top1_pos` in the output CSV.

## Python API

```python
from prform import PRFormPredictor

predictor = PRFormPredictor()                          # auto-detect device, bundled weights
records = predictor.predict_fasta("input.fasta", top_k=3)

for r in records:
    print(r["accession_id"], f"{r['sequence_prob']:.3f}")
    for t in r["top"]:
        print("  pos=", t["pos"], "type=", t["type"], "prob=", t["prob"])
```

## Hardware

CPU works for short sequences. GPU is recommended for inputs >1 Mb total;
`prform` uses CUDA automatically when available.

## License

MIT
