# prform

Predict programmed ribosomal frameshift (PRF) sites in RNA sequences.

`prform` is a deep-learning tool that scores every nucleotide in an RNA
sequence for the probability that a -1 or +1 frameshift event occurs there.
Predictions come from a SpliceAI-style 1D residual network with a 10 kb
receptive field, calibrated against a held-out evaluation set so the
output probabilities are directly interpretable.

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
git clone https://github.com/khoang99/prform.git
cd prform
pip install -e .[dev]
```

## Usage

```bash
prform input.fasta -o predictions.csv
```

This writes one row per FASTA record with calibrated scores: the probability
that the record contains a PRF site, and the top three predicted peak
positions with their type (-1 / 0 / +1) and flank-tolerant probabilities.

To also dump the full per-nucleotide probability tracks:

```bash
prform input.fasta -o predictions.csv --profiles profiles.h5
```

`profiles.h5` contains, for each record, the raw and calibrated 3-class
tracks plus the two flank-tolerant tracks. Layout:

```
records/
    accession_id  (R,) str
    length        (R,) int
    ...
profiles/
    flat_offset   (R+1,) int   start indices into the flat arrays
    raw_probs_3   (3, total_L) float32
    cal_probs_3   (3, total_L) float32
    flank_minus1  (total_L,)   float32
    flank_plus1   (total_L,)   float32
```

Slice a record's profile in Python:

```python
import h5py
with h5py.File("profiles.h5") as f:
    off = f["profiles/flat_offset"][:]
    for i, acc in enumerate(f["records/accession_id"][:]):
        s, e = off[i], off[i + 1]
        prf_track = f["profiles/cal_probs_3"][1, s:e] + f["profiles/cal_probs_3"][2, s:e]
```

## Python API

```python
from prform import PRFormPredictor

predictor = PRFormPredictor()                      # loads bundled weights
results = predictor.predict_fasta("input.fasta")   # list of dicts
# or
results = predictor.predict_sequences([("rec1", "ACGT" * 1000)])
```

Each result entry has `accession_id`, `length`, `sequence_prob`,
`raw_probs_3` (3, L), `cal_probs_3` (3, L), `flank_minus1` (L,),
`flank_plus1` (L,), and a `top` list of peak summaries.

## Hardware

CPU works. GPU is faster — `prform` automatically uses CUDA when available.
For long sequences (>1 Mb total input) a GPU is recommended.

## License

MIT
