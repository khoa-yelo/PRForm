# prform

Predict programmed ribosomal frameshift (PRF) sites in RNA sequences.

`prform` is a deep-learning tool that scores every nucleotide in an RNA
sequence for the probability that a -1 or +1 frameshift event occurs there.
Predictions come from a 1D residual network with a 10 kb receptive
field, calibrated against a held-out evaluation set so the output
probabilities are directly interpretable.

The trained model checkpoint and calibrator are bundled with the package —
no separate download is required.

## Install

From PyPI:

```bash
pip install prform
```

From bioconda:

```bash
conda install -c bioconda prform
```

From source (development):

```bash
git clone https://github.com/khoa-yelo/PRForm.git
cd PRForm/prform_pkg
pip install -e .[dev]
```

## Usage

```bash
prform input.fasta --outdir results/
```

Writes two files into `results/`:

- `predictions.csv` — one row per FASTA record: calibrated `sequence_prob`,
  plus the top-k predicted peak positions with their frameshift type
  (-1 PRF, +1 PRF, or no frameshift detected),
  calibrated PRF probability, and flank-tolerant probabilities.
- `predictions.h5` — full per-nucleotide calibrated probability tracks.

`predictions.h5` layout:

```
records/
    accession_id     (R,) str
    length           (R,) int
    sequence_prob    (R,) float32
    top{k}_pos       (R,) int      # k = 1..top_k
    top{k}_prob      (R,) float32
    top{k}_type      (R,) int8     # -1 PRF, +1 PRF, or 0 = no frameshift detected
    top{k}_flank_minus1  (R,) float32
    top{k}_flank_plus1   (R,) float32
per_nucleotide/
    {accession_id}/                # one group per FASTA record
        no_PRF_prob      (L,) float32
        minus1_PRF_prob  (L,) float32
        plus1_PRF_prob   (L,) float32
        flank_minus1     (L,) float32
        flank_plus1      (L,) float32
```

Read a record's per-nucleotide tracks in Python:

```python
import h5py
with h5py.File("results/predictions.h5") as f:
    for acc in f["records/accession_id"][:]:
        g = f[f"per_nucleotide/{acc}"]
        minus1 = g["minus1_PRF_prob"][:]
        plus1  = g["plus1_PRF_prob"][:]
        prf_track = minus1 + plus1
```

## Test the install

`prform` ships with small FASTA fixtures (positives with known PRF sites,
negatives without) so you can verify the install end-to-end without any
external data:

```bash
EX=$(python -c "from prform import examples_dir; print(examples_dir())")

# positive: should report a peak near the labeled site
prform "$EX/positive/influenza_pax.fasta" --outdir /tmp/prform_pos

# negative: should report a low sequence_prob
prform "$EX/negative/nanovirus.fasta" --outdir /tmp/prform_neg

cat /tmp/prform_pos/predictions.csv
cat /tmp/prform_neg/predictions.csv
```

Expected behavior:

| fixture | labeled site | what to look for |
| --- | --- | --- |
| `positive/influenza_pax.fasta` | +1 PRF @ pos 582 | `top1_pos` within a few nt of 582, `top1_type == 1` |
| `positive/coronavirus_khosta2.fasta` | -1 PRF @ pos 13248 | `top1_pos` near 13248, `top1_type == -1` |
| `positive/phage_tyson.fasta` | -1 PRF @ pos 10279 | `top1_pos` near 10279, `top1_type == -1` |
| `negative/*.fasta` | none | `sequence_prob` close to 0 |

Each positive FASTA header carries the labeled site for easy comparison.

## Python API

```python
from prform import PRFormPredictor

predictor = PRFormPredictor()                      # loads bundled weights
results = predictor.predict_fasta("input.fasta")   # list of dicts
# or
results = predictor.predict_sequences([("rec1", "ACGT" * 1000)])
```

Each result entry has `accession_id`, `length`, `sequence_prob`,
`cal_probs_3` (3, L), `flank_minus1` (L,), `flank_plus1` (L,), and a
`top` list of peak summaries.

## Hardware

CPU works. GPU is faster — `prform` automatically uses CUDA when available.
For long sequences (>1 Mb total input) a GPU is recommended.

## License

MIT
