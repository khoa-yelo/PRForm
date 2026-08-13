<p align="center">
  <img src="PRForm_Logo.png" alt="PRForm logo" width="360">
</p>

# PRForm

Deep-learning Prediction of Programmed Ribosomal Frameshift (PRF) sites in
Viral genomes.

`prform` scores every nucleotide in genome sequence for the
probability of a -1 or +1 frameshift event. The model is a 1D residual
network with a 10 kb receptive field, trained on ~50,000 deduplicated NCBI
viral genomes (Feb 2026). The trained checkpoint and calibrator are
bundled with the package and ready to run.


## Install

From PyPI:

```bash
pip install prform
```

From bioconda (**work in progress** — the recipe is submitted but not yet on
the channel; use pip for now):

```bash
conda install -c conda-forge -c bioconda prform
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

# 3. unknown coding strand? score both orientations
prform predict contigs.fasta --outdir prform_test/contigs --both-strands
```

## Output

Each `predict` run writes two files into `--outdir`:

```
results/
    predictions.csv     one row per FASTA record (summary)
    predictions.h5      full per-nucleotide calibrated probability tracks
```

### `predictions.csv` — one row per record

| column | meaning |
| --- | --- |
| `accession_id` | FASTA record id (the first whitespace-separated token of the header) |
| `length` | sequence length in nt |
| `top{k}_pos` | 1-indexed nt position of the k-th highest predicted peak (k = 1 … `--top-k`, default 3); `-1` if no peak |
| `top{k}_minus1_PRF_prob` | calibrated P(-1 PRF) at that position — the same value as the per-nucleotide track |
| `top{k}_plus1_PRF_prob` | calibrated P(+1 PRF) at that position |
| `top{k}_type` | predicted frameshift class at that peak: `-1` (-1 PRF), `+1` (+1 PRF), or `0` (no frameshift detected) |

Peaks are ranked by `minus1_PRF_prob + plus1_PRF_prob` — the most
frameshift-like positions, whichever direction. `top{k}_type` is the argmax
over all three classes, so it is `0` when `no_PRF` outweighs the two together.

A practical reading: `top1_type` answers *"is there a PRF, and which kind?"*;
`top1_pos` answers *"where?"*.

With `--both-strands` the `top{k}_*` columns are duplicated into `fwd_`- and
`rev_`-prefixed blocks so both orientations are reported. See [prform_pkg/README.md](prform_pkg/README.md#scoring-both-strands).


### `predictions.h5` — full per-nucleotide tracks

```
records/                              # per-record summary scalars (R = number of records)
    accession_id     (R,) str
    length           (R,) int
    top{k}_pos             (R,) int
    top{k}_minus1_PRF_prob (R,) float32
    top{k}_plus1_PRF_prob  (R,) float32
    top{k}_type            (R,) int8   # -1, 0, or +1
per_nucleotide/                       # one group per FASTA record
    {accession_id}/                   # L = length of that record
        no_PRF_prob      (L,) float32
        minus1_PRF_prob  (L,) float32
        plus1_PRF_prob   (L,) float32
```

The three `*_PRF_prob` arrays are the calibrated 3-class probabilities at
every nucleotide.

With `--both-strands`, `records/` gains the same `fwd_`/`rev_` prefixes as the
CSV, and each record's tracks split into `fwd/` and `rev/` subgroups — both
mirrored into forward-genome coordinates, so index `i` means position `i+1` of
your input either way.

Read a record's tracks in Python:

```python
import h5py
with h5py.File("results/predictions.h5") as f:
    for acc in f["records/accession_id"].asstr()[:]:
        g = f[f"per_nucleotide/{acc}"]
        prf_track = g["minus1_PRF_prob"][:] + g["plus1_PRF_prob"][:]   # P(any PRF) per nt
```



## Python API

```python
from prform import PRFormPredictor

predictor = PRFormPredictor()                          # auto-detect device, bundled weights
records = predictor.predict_fasta("input.fasta", top_k=3)

for r in records:
    print(r["accession_id"], r["strand"])
    for t in r["top"]:
        print("  pos=", t["pos"], "type=", t["type"],
              "P(-1)=", t["minus1_PRF_prob"], "P(+1)=", t["plus1_PRF_prob"])
```

Each entry has `accession_id`, `length`, `strand`, the three per-nucleotide
tracks `no_PRF_prob` / `minus1_PRF_prob` / `plus1_PRF_prob` (each `(L,)`
float32, named as in `predictions.h5`), and `top` — a list of
`{pos, minus1_PRF_prob, plus1_PRF_prob, type}`. With `both_strands=True`, `r["fwd"]` and `r["rev"]` hold
each orientation's own tracks and `top`.

## Hardware

`prform` uses CUDA automatically when available, otherwise falls back to CPU.
Runtime scales approximately linearly with total nucleotides scored.

Benchmark (`prform predict`, batch size 36, prform 0.1.5, torch 2.5.1):

| Input | Total bp | CPU (8-thread Xeon) | GPU (1× H100 80GB) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 1,000 viral genomes (mean 56.8 kb) | 56.8 Mb | 7 min 50 s | 28 s | ~16.5× |
| 5,000 viral genomes (mean 43.4 kb) | 216.8 Mb | 31 min 53 s | 1 min 42 s | ~18.7× |

Sustained throughput is ~0.12 Mb/s on the CPU node and ~2.1 Mb/s on an H100.
Peak resident memory was 9.1 GB (CPU) / 9.5 GB (GPU) on the 5k-record run.

## License

MIT
