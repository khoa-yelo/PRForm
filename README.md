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

From PyPI (the version used by this web application):

```bash
pip install prform==0.2.1
```

From bioconda:

```bash
conda install -c bioconda prform
```

For local development of this web application (Python 3.12):

```powershell
git clone https://github.com/khoa-yelo/PRForm.git
cd PRForm
python -m venv .venv-web
.\.venv-web\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv-web\Scripts\python.exe -m pytest tests -q
```

On Linux/macOS, use `.venv-web/bin/python` instead. Local development and CI
install the published PRForm version pinned in `requirements-web.txt`; this
repository does not maintain a separate copy of the Python package source.
The Conda dependencies in `environment-web.yml` are needed to run Prokka;
installing the Python requirements alone does not install that external tool.

The EC2 Docker image and Linux CI install `torch==2.14.0+cpu` from the
[official PyTorch CPU index](https://download.pytorch.org/whl/cpu).
`requirements-cpu.txt` also constrains the subsequent pip installation, keeping
the CUDA dependency stack out of this CPU deployment. Image builds check the
installed backend and a small tensor operation without loading model or job data.

## Quick start

```bash
# 1. copy bundled example FASTAs into your working directory
prform download-examples ./prform_examples

# 2. run a prediction (positive: should peak near the labeled site)
prform predict prform_examples/plus1_PRF/influenza_pax.fasta \
    --outdir prform_test/plus1
```

## Output (PRForm 0.2.1)

This repository pins `prform==0.2.1` in `requirements-web.txt`. The format
below describes that published release. The Python package, CLI files, and
web response are separate interfaces; the web adapter retains a few legacy
field names for compatibility.

Each CLI `predict` run writes these files into `--outdir`:

```text
results/
    predictions.csv     ranked candidate summaries, one row per FASTA record
    predictions.h5      summaries and per-nucleotide class probabilities
```

### CSV columns

For the default single-strand CLI output:

| Column | Meaning |
| --- | --- |
| `accession_id` | FASTA record identifier |
| `length` | Record length in nucleotides |
| `top{k}_pos` | Candidate position, starting at 1; `-1` is an empty slot, not a real candidate |
| `top{k}_minus1_PRF_prob` | P(-1) at that position |
| `top{k}_plus1_PRF_prob` | P(+1) at that position |
| `top{k}_type` | Returned candidate class: `-1`, `0`, or `+1` |

`k` runs from 1 through the requested top-K count. Model candidates are ranked
by P(-1) + P(+1). Their class is determined by the largest of P(0), P(-1), and
P(+1); a ranked position can therefore have class 0. P(PRF) at a position is
the sum of its two PRF class probabilities.

The 0.2.1 CLI does not write `sequence_prob`, `top{k}_prob`, or flank-score
columns. In both-strands mode, its peak columns use `fwd_` and `rev_` prefixes
instead of the unprefixed peak columns.

Web downloads also include `strand`. With both strands enabled, the web CSV
retains the selected strand's unprefixed candidate columns and adds the
`fwd_` and `rev_` columns. These web additions are defined in
[`prform_web/prediction.py`](prform_web/prediction.py).

### HDF5 layout

The default single-strand CLI file has this structure. `R` is the number of
input records and `L` is the length of the corresponding record.

```text
records/
    accession_id              (R,) string
    length                    (R,) integer
    top{k}_pos                (R,) integer
    top{k}_minus1_PRF_prob     (R,) float32
    top{k}_plus1_PRF_prob      (R,) float32
    top{k}_type               (R,) int8
per_nucleotide/
    {accession_id}/
        no_PRF_prob            (L,) float32
        minus1_PRF_prob        (L,) float32
        plus1_PRF_prob         (L,) float32
```

The three arrays contain the calibrated class probabilities at each position.
Array index 0 corresponds to position 1. There are no sequence-level or flank
probability datasets in this format. The CLI can omit `per_nucleotide/` when
its `--no-per-nucleotide` option is used.

In both-strands CLI files, the summary fields have `fwd_` and `rev_` prefixes,
and each record's tracks appear under `fwd/` and `rev/` subgroups. Both use
input-sequence coordinates. Web HDF5 downloads additionally retain the
selected flat tracks and unprefixed summary, and add `records/strand`.

### Web response and frontend labels

The browser receives the backend's adapted JSON response, not the raw Python
result. For newly processed jobs using 0.2.1:

| Web field | Meaning / display |
| --- | --- |
| `records[].sequence_prob` | For `sequence_prob_kind=max_per_position_prf`, the maximum P(-1) + P(+1) in the displayed model tracks; displayed as **Maximum per-position P(PRF)** |
| `records[].sequence_prob_kind` | Declares `max_per_position_prf`, `legacy_sequence_probability`, or `unknown`; an absent/unrecognized marker is ambiguous |
| `records[].probability_strand` | Orientation of the displayed model tracks, or `null` when not recorded; can differ from an annotation call's `strand` |
| `records[].top_peaks` | Ranked candidates adapted from the package's `top` list; empty slots are omitted |
| `top_peaks[].prob` | P(-1) + P(+1) at that candidate position |
| `top_peaks[].no_PRF_prob` | P(0) at that position |
| `top_peaks[].minus1_PRF_prob` | P(-1) at that position |
| `top_peaks[].plus1_PRF_prob` | P(+1) at that position |
| `top_peaks[].type` | Candidate class; the UI limits its no-PRF summary to the returned ranked candidates |
| `top_peaks[].source` | Identifies model calls or calls supplied by annotation |
| `top_peaks[].flank_minus1`, `top_peaks[].flank_plus1` | API compatibility fields set to JSON `null`; the package does not return these scores and the frontend ignores them |

The legacy 0.1.5 contract used `sequence_prob` for a separately calibrated
sequence-level probability. The current adapter's same-named field is a
maximum per-position score. **Those two meanings are not interchangeable.**
The frontend uses the explicit meaning marker for its label. Unmarked saved
responses, including jobs created by earlier revisions of the 0.2.1 web
adapter, display **Stored score (meaning unspecified)**. The current package
version is not proof of a saved response's meaning. A recognized legacy
marker displays **Legacy sequence probability**. The three class probabilities
remain separate; unavailable values are shown as `n/a`, not zero. Non-finite
plot values are omitted as gaps.
When a candidate's class probability is missing, its summary keeps the class
label and shows `n/a`; it does not substitute the combined `prob` score.

Annotation-assisted submissions can supply candidate sites and classes from
a GFF file. The View table identifies those calls as **Annotation**. Their
order follows the annotation adapter's coordinate order, not model-score
ranking. Their class need not agree with the largest model class probability.
For marked current records, JSON scores are serialized from the displayed
model tracks; internal annotation sentinel scores are not model probabilities.
The frontend's combined column is computed only from the two available class
probabilities, including when tracks cannot be loaded. It does not fall back
to an ambiguous legacy `peak.prob` or annotation sentinel.

Annotation can select a different strand. The existing annotation code uses
the matching model view when available; if that orientation was not scored,
the existing tracks remain on their original orientation. `probability_strand`
and the View note distinguish that case. This audit does not change strand
selection, ranking, or translation algorithms.

Prokka annotation, the original input sequence, and optional six-frame
translations are separate outputs. Missing protein context does not mean the
original sequence is missing. Sequence-loading failures and unavailable
protein context have separate frontend messages.

Previously saved CSV, HDF5, and ZIP artifacts are served unchanged. A frontend
update does not rewrite them. The mappings above apply to newly processed
0.2.1 jobs; older artifacts may retain the legacy layout.

Implementation references:

- [`prform_web/prediction.py`](prform_web/prediction.py): adaptation, exports, and JSON fields.
- [`frontend/components/results-workspace.tsx`](frontend/components/results-workspace.tsx): labels and displayed values.
- [`tests/test_download_schema.py`](tests/test_download_schema.py): synthetic checks of export fields and track consistency.

## Python API response

The published 0.2.1 predictor returns a list of record dictionaries:

| Key | Type / structure |
| --- | --- |
| `accession_id` | String |
| `length` | Integer |
| `strand` | `+` or `-` |
| `no_PRF_prob` | One-dimensional float32 array of length `L` |
| `minus1_PRF_prob` | One-dimensional float32 array of length `L` |
| `plus1_PRF_prob` | One-dimensional float32 array of length `L` |
| `top` | List of dictionaries with `pos`, `minus1_PRF_prob`, `plus1_PRF_prob`, and `type` |
| `fwd`, `rev` | Each orientation's three named tracks and `top` list, or `None` when both-strands mode is disabled |

This raw response does not contain public `sequence_prob`, `cal_probs_3`,
flank-score arrays, or a combined peak `prob` field. The web adapter constructs
its compatibility fields after receiving the package response.

To inspect the structure of an already returned `records` object without
printing sequence content or statistical values:

```python
for record in records:
    print("Record fields:", sorted(record.keys()))
    print("Peak fields:", sorted(record["top"][0].keys()) if record["top"] else [])
```

## Annotation failures

The container installs `procps` and sets `SHELL=/bin/bash`: GNU Parallel needs
`ps` to inspect its parent process, and its generated pipe-job launcher needs
a configured shell in non-login workers. Image builds verify that pipeline
with ordinary dummy text; checking tool versions alone does not detect this
missing runtime dependency. The check can
also be run with `python -m prform_web.runtime_check` inside the activated
container environment. It does not open sequences or job data.

When Prokka annotation is requested, a failed attempt is not automatically
retried with `--noanno` or replaced with coordinate-only output. The original
attempt diagnostics are retained. Completed predictions remain available when
annotation fails, and the results page shows **Completed with annotation
warning** with a link to the annotation log.

The status response keeps `status: "done"` so predictions remain downloadable,
sets `stage: "predictions completed; annotation failed"`, and includes the warning
in `error_message`. The results response also includes a `warnings` entry with
`code: "annotation_failed"`. `annotation.log` is available through the downloads
and in the job ZIP. Successful, disabled, and supplied annotations have no
failure warning. Existing job files are not rewritten by this change.

## Reading frames and hypothetical fusion products

A model's 1-based candidate position does not by itself establish a protein
junction. The viewer uses CDS strand and GFF phase to establish the original
reading frame. At an interior codon position it leaves the candidate unchanged
and takes the preview junction from that codon's last base, stating both
positions. A hypothetical fusion includes that complete upstream codon, then
starts one nucleotide before or after the next original-frame codon start for
-1 or +1, respectively. Browser and Python exports use this same convention.

This is a conservative preview contract, not a universal claim about PRF
mechanisms. Missing CDS phase and upstream stops leave the fusion unresolved;
the viewer then shows reading-frame context. A gene annotated in several pieces
(exons, or an annotated slippage such as ORF1ab) is joined in reading order
where no one-piece CDS covers the position. Selecting a single piece is a local
preview, not the complete joined protein. Product exports select their FASTA record
explicitly, use a gene row only where no CDS covers the site, record
`junction_site` next to `prf_site`, and are included in the job ZIP under
`products/`. Existing saved exports are unchanged.

See [the coordinate contract, primary references, and regression commands](docs/frameshift-coordinate-contract.md).
The annotation rules are documented in the [GFF3 specification](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md#description-of-the-format)
and [NCBI's ribosomal-slippage guidance](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/reference-docs/file-formats/annotation-files/about-ncbi-gff3/#ribosomal-slippage).

## FASTA record IDs in web submissions

Record IDs (the first word after `>`) appear in result links, so the web API
replaces every character other than letters, digits, `.`, `_` and `-` with an
underscore before validation and processing. For example,
`hCoV-19/USA/CA-1/2020|EPI_ISL_402124` becomes
`hCoV-19_USA_CA-1_2020_EPI_ISL_402124`. Header descriptions after the ID are
preserved. Pasted, uploaded, and embedded FASTA use the same rule. Matching GFF
sequence IDs, `##sequence-region` directives, and embedded FASTA headers are
updated together; GFF attributes are preserved. The results page lists each
renamed record with its submitted name, and the job ZIP includes the list as
`renamed_records.json`. Two IDs that would become identical are rejected with
a message naming both.

## Synthetic output-contract checks

Maintained tests stay in the repository for development and CI. The backend
Docker build includes only the dependency manifests and Python runtime source
under `prform_web/` and `annotations/`; tests, documentation, local reports,
environments and data directories are excluded from its build context.
The frontend is built and deployed separately. Example data remains supplied
through the installed package or the configured external example directory.

```powershell
.venv-web/Scripts/python.exe -m pytest tests/test_output_contract.py tests/test_download_schema.py -q -p no:cacheprovider
node --test frontend/tests/output-format.test.cjs
```

These checks use constructed records, temporary synthetic exports, and mocked
responses. They do not run a predictor, load bundled example sequences, or
verify numerical or biological correctness. The UI tests exercise rendered
markup and mocked component effects, not a live browser or real job page.

## Hardware

`prform` uses CUDA automatically when available, otherwise falls back to CPU.
Runtime scales approximately linearly with total nucleotides scored.

Historical benchmark (`prform predict`, batch size 36, prform 0.1.5, torch 2.5.1).
These measurements are not a benchmark of the currently pinned 0.2.1 release:

| Input | Total bp | CPU (8-thread Xeon) | GPU (1× H100 80GB) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 1,000 viral genomes (mean 56.8 kb) | 56.8 Mb | 7 min 50 s | 28 s | ~16.5× |
| 5,000 viral genomes (mean 43.4 kb) | 216.8 Mb | 31 min 53 s | 1 min 42 s | ~18.7× |

Sustained throughput is ~0.12 Mb/s on the CPU node and ~2.1 Mb/s on an H100.
Peak resident memory was 9.1 GB (CPU) / 9.5 GB (GPU) on the 5k-record run.

## License

MIT
