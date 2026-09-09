<p align="center">
  <img src="frontend/public/PRForm_Logo.png" alt="PRForm logo" width="360">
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

## Web application (`aws` branch)

The `aws` branch also contains the deployable PRForm web application:

- `prform_web/`: FastAPI API, Celery tasks, database models, and artifacts.
- `frontend/`: statically exported Next.js frontend for S3 and CloudFront.
- `annotations/`: Prokka, PRF product, and six-frame ORF helpers.
- `Dockerfile` and `docker-compose.aws.yml`: EC2 backend deployment.

The production web image installs the published, pinned `prform==0.2.1`
package from `requirements-web.txt`. The checked-in `prform_pkg/` directory is
the package source, but it is not installed as the production web predictor.

Start the backend stack:

```bash
cp .env.aws.example .env.aws
docker compose --env-file .env.aws -f docker-compose.aws.yml up -d --build
```

The stack runs FastAPI on port `8000`, a Celery worker and beat scheduler,
PostgreSQL, and Redis. Its health endpoint is `http://localhost:8000/healthz`.

For local frontend development, start the backend and then run:

```powershell
Set-Location frontend
$env:NEXT_PUBLIC_API_BASE_URL = "http://localhost:8000"
npm ci
npm run dev
```

Open `http://localhost:3000`. The **Score both strands** option is off by
default. When enabled, PRForm scores the forward sequence and reverse
complement, keeps the winning orientation in the main result tracks, and
includes `fwd` and `rev` views in CSV/HDF5 artifacts. Reverse positions stay
in the input genome's coordinate system.

Build the production static frontend with its public API URL:

```bash
cd frontend
NEXT_PUBLIC_API_BASE_URL=https://prform.bio npm run build:static
aws s3 sync out s3://YOUR_BUCKET_NAME
```

Full infrastructure notes are in `AWS_DEPLOYMENT.md`.

Web CSV and HDF5 downloads use the per-peak class-probability fields documented
below. They also retain `strand` and the winning orientation's unprefixed peak
summary when both strands are scored. Compute P(PRF) at a position by adding
its `minus1_PRF_prob` and `plus1_PRF_prob`; exports no longer include the legacy
`sequence_prob`, `top{k}_prob`, or flank summary fields. The browser/API retains
its legacy `sequence_prob` key for compatibility (the maximum per-position
sum, not a separate sequence-level model probability).

This download-format change applies to newly processed jobs. Previously saved
CSV, HDF5, and ZIP artifacts are served unchanged; submitting a new job produces
the updated format.

### Web test data and result guide

The web submission page includes one-click packaged examples for an influenza
`+1` PRF, Khosta-2 `-1` PRF, and a nanovirus no-PRF control. Each button
loads the same fixture bundled in the pinned PyPI package and displays its
expected outcome before submission. The public `/help/` page explains the
input options, the `0` / `-1` / `+1` per-nucleotide probability tracks,
no-PRF results, annotation behavior, the zoomed DNA/protein codon view, and
the downloadable artifacts.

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
