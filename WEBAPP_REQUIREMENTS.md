# PRForm Web App — Design Requirements

**Status:** Draft v1
**Owner:** Khoa Hoang (khoang99@stanford.edu)
**Last updated:** 2026-05-07

This document specifies a public-facing web application that wraps the
[`prform`](./prform_pkg) Python package so any researcher can predict
programmed ribosomal frameshift (PRF) sites in a viral genome from a browser,
without installing anything.



---

## 1. What PRForm does (background you need)

`prform` is a deep-learning tool. Given a nucleotide sequence (forward strand,
ACGT/U), it returns:

- **One per-record probability** (`sequence_prob`) — likelihood the genome
  contains *any* PRF event.
- **Three per-nucleotide probability tracks** of length `L` (genome length):
  `no_PRF_prob`, `minus1_PRF_prob`, `plus1_PRF_prob`. They sum to ~1 at every
  position.
- **Two per-nucleotide flank tracks**: `flank_minus1`, `flank_plus1` — flank-
  tolerant probabilities used as smoothed/secondary signals.
- **Top-K peaks**: for each record, the top-K positions by combined PRF
  probability, each labeled with type (`-1 PRF`, `+1 PRF`, or `0 = none`).

Reference for the exact output schema: see `prform_pkg/README.md` ("`predictions.h5`
layout").

To install 
```
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ prform==0.1.5
```

`prform predict input.fasta --outdir results/` is the canonical CLI invocation. See `README.md` for more details.


The web app is a UI + job runner around this call, plus annotation overlays
and an interactive frameshift-product viewer.

---

## 2. Goals

### Goals
1. Let a user submit one or more FASTA records via paste or upload, run PRForm,
   and see results in the browser within a single session.
2. Visualize per-nucleotide probability tracks alongside genome annotations
   (Prokka CDS calls and 6-frame translations).
3. Let the user **interactively reposition** a candidate frameshift site and
   recompute the predicted frameshift product in real time, because the model's
   peak position is not always nucleotide-precise.
4. Be runnable on the public internet by anonymous users.

---

## 3. Primary user and use case

**User:** virologist or bioinformatician, comfortable with FASTA and basic
genome browser concepts (think IGV/JBrowse user). Not necessarily a programmer.

**Canonical flow:**
1. User lands on the page, pastes a viral genome FASTA (or uploads).
2. User toggles annotation options (Prokka on/off, 6-frame on/off — see §6.2).
3. User clicks **Run**. UI shows job status; long jobs poll until ready.
4. User lands on a results page:
   - Per-record summary table (top-K peaks, sequence_prob).
   - Interactive genome track view with PRF probability + annotations.
   - For a selected peak: predicted frameshift product (amino acid sequence
     before and after the shift), editable by dragging the shift position.
5. User downloads the raw `predictions.csv` / `predictions.h5` if they want.

---

## 4. Functional requirements

### 4.1 Input

- **FASTA via textarea**: multi-record allowed. Standard FASTA grammar
  (`>header\nACGT...`). Whitespace inside sequence lines is tolerated.
- **FASTA via file upload**: `.fasta`, `.fa`, `.fna`, `.txt`. Also accept
  `.fasta.gz` / `.fa.gz` (gzip-decompress server-side).
- **Validation (client + server):**
  - Reject non-IUPAC nucleotide characters with a clear error pointing at the
    offending record/position.
  - Allow ambiguous bases (N, R, Y, etc.) — PRForm handles these.
  - Hard limits (configurable, defaults below):
    - Max records per submission: **20**
    - Max single-record length: **500 kb**
    - Max total submitted bp: **2 Mb**
    - Max raw upload size: **20 MB**
  - On limit violation, return a 400 with a human-readable message; do not
    silently truncate.

### 4.2 Run options exposed to the user

| Option | Default | Notes |
|---|---|---|
| Run Prokka annotation | **on** | Server-side, required dependency. |
| Generate 6-frame translation | **on** | Cheap, computed server-side. |
| Top-K peaks to report | 3 | Slider/input, range 1–10. |
| Device | auto | Hidden from UI; backend picks GPU if available. |

The `--checkpoint`, `--calibrator`, `--batch-size` CLI flags are **not**
exposed in the UI.

### 4.3 Job lifecycle (async, polling-based)

Required because Prokka can take minutes and PRForm inference scales with
genome length × record count.

States: `queued → running → done | failed | expired`.

- POST `/api/jobs` accepts the FASTA + options, returns `{job_id, status_url}`.
- GET `/api/jobs/{id}` returns current state, progress (0–100 if known, else
  indeterminate), and a stage label (`"validating"`, `"running prokka"`,
  `"running prform"`, `"packaging results"`, `"done"`).
- Frontend polls every 2s while `queued`/`running`. Switch to 5s after 60s of
  polling to reduce load.
- On `done`, GET `/api/jobs/{id}/results` returns the structured payload (§5).
- On `failed`, response includes a sanitized error message safe to display.
- Jobs and their artifacts expire **24 hours** after completion; the API
  returns 410 Gone after that (configurable).

### 4.4 Results display

Three panels, all on one results page:

**Panel A — Records summary table.** One row per FASTA record. Columns:
`accession`, `length`, `sequence_prob`, top-1 peak (pos / type / prob), and
an "Inspect" button that focuses Panel B/C on that record.

**Panel B — Genome browser track.** For the focused record:
- X axis = nucleotide position, 1-indexed, matching PRForm's convention.
- Track 1: `minus1_PRF_prob` (one color, e.g. blue).
- Track 2: `plus1_PRF_prob` (another color, e.g. orange).
- Track 3 (optional, toggleable): `flank_minus1`, `flank_plus1`.
- Track 4: Prokka CDS annotations as colored arrows showing strand and
  reading frame (frame 0/1/2 distinguishable).
- Track 5: 6-frame translation — six rows (frames +1/+2/+3/-1/-2/-3) showing
  ORFs as bars and stop codons as ticks. Hovering a region shows the
  translated AA sequence.
- Top-K peaks rendered as draggable markers on top of Tracks 1/2.
- Pan + zoom (mouse wheel + drag). Linked navigation to a "minimap" overview.
- Hover tooltip: position, all three PRF probabilities at that base.
- Use a real genome-browser library (igv.js, JBrowse 2 embedded, or
  pileup.js). Do **not** hand-roll this from D3 unless you have a strong
  reason.

**Panel C — Frameshift product viewer.** Driven by the currently selected
peak in Panel B. See §6.3 for the interaction details.

### 4.5 Downloads

A "Download raw outputs" menu on the results page exposes:
- `predictions.csv` (verbatim CLI output)
- `predictions.h5` (verbatim CLI output)
- `prokka.gff` (if Prokka was run)
- `six_frame.fasta` (if 6-frame was generated)
- A `bundle.zip` containing all of the above.

---

## 5. Data contracts

### 5.1 `POST /api/jobs` (request)

`multipart/form-data` so a file upload and a JSON options blob coexist.

```
fasta_file: <optional file>
fasta_text: <optional string>   # exactly one of {fasta_file, fasta_text}
options:    <json string>
```

`options` schema:

```json
{
  "run_prokka": true,
  "run_six_frame": true,
  "top_k": 3
}
```

### 5.2 `GET /api/jobs/{id}/results` (response)

Frontend never reads `.h5` directly; backend reshapes it into JSON. The wire
format mirrors the `prform` output schema so it's easy to map:

```json
{
  "job_id": "...",
  "options": { "run_prokka": true, "run_six_frame": true, "top_k": 3 },
  "records": [
    {
      "accession_id": "NC_002645.1",
      "length": 27317,
      "sequence_prob": 0.97,
      "top_peaks": [
        { "rank": 1, "pos": 13392, "prob": 0.91, "type": -1,
          "flank_minus1": 0.88, "flank_plus1": 0.02 }
      ],
      "tracks_url": "/api/jobs/{id}/records/NC_002645.1/tracks",
      "annotations": {
        "prokka_url":   "/api/jobs/{id}/records/NC_002645.1/prokka.gff",
        "six_frame_url":"/api/jobs/{id}/records/NC_002645.1/sixframe.json"
      }
    }
  ],
  "downloads": {
    "csv": "/api/jobs/{id}/predictions.csv",
    "h5":  "/api/jobs/{id}/predictions.h5",
    "bundle": "/api/jobs/{id}/bundle.zip"
  }
}
```

### 5.3 `GET .../tracks` (response)

Per-nucleotide arrays for one record. Length = `record.length`. Use a compact
binary format (recommended: `application/octet-stream` of float32 little-endian
arrays, with array order documented in headers, or a JSON envelope wrapping
base64-encoded float32 buffers). **Do not** ship one number per JSON token for
500 kb sequences — that's 5 MB of JSON per track.

```
no_prf:        float32[L]
minus1_prf:    float32[L]
plus1_prf:     float32[L]
flank_minus1:  float32[L]
flank_plus1:   float32[L]
```

### 5.4 6-frame translation (response)

```json
{
  "frames": {
    "+1": { "aa": "M...*..", "stops": [123, 456, ...], "orfs": [{"start": 1, "end": 120, "aa": "M..."}] },
    "+2": { ... },
    "+3": { ... },
    "-1": { ... },
    "-2": { ... },
    "-3": { ... }
  }
}
```

Positions are nucleotide coordinates on the input strand (1-indexed). For
negative frames, ORFs are reported in input-strand coordinates.

### 5.5 Prokka output

Serve the raw GFF3 from Prokka. Frontend parses GFF directly (existing libs in
igv.js/JBrowse handle this).

---

## 6. The three pieces that need extra care

### 6.1 PRForm integration

- Backend imports `prform.PRFormPredictor` directly (do not shell out to the
  CLI). See `prform_pkg/prform/predictor.py`.
- Run inference in a worker process with GPU access if available, CPU fallback
  otherwise. **Do not** load the model per-request — load once at worker boot
  and reuse.
- Stream progress: `PRFormPredictor` doesn't currently emit progress events,
  so coarse progress is fine (`"running prform"` until done). If you need
  finer progress, wrap the predictor's batch loop.

### 6.2 Annotation pipeline

Both annotations run **after** input validation, **in parallel** with PRForm
inference where possible (they don't depend on each other).

**Reuse the existing scripts in [`annotations/`](./annotations) — do not
rewrite them.** They already encode the conventions Khoa expects (kingdom
flag, frame label format, ORF rules). Either shell out to them, or — preferred
— import their functions directly. They're plain Python with argparse.

| Script | Purpose | CLI signature |
|---|---|---|
| [`annotations/virus_annotate.py`](./annotations/virus_annotate.py) | Prokka wrapper. Hardcodes `--kingdom Viruses`. | `python virus_annotate.py -i in.fa -o out_dir/ --threads N [--prefix X] [--metagenome] [-f]` |
| [`annotations/six_frame_translate.py`](./annotations/six_frame_translate.py) | 6-frame translation; multi-FASTA out (`+1/+2/+3/-1/-2/-3`). | `python six_frame_translate.py -i in.fa -o out.faa [--table 1] [--min-length 10]` |
| [`annotations/orf_finder.py`](./annotations/orf_finder.py) | All-frame ORF finder. Emits NT FASTA + AA FASTA + BED6. | `python orf_finder.py -i in.fa -o orfs_nt.fa --output-aa orfs_aa.fa --output-bed orfs.bed --min-length 100 [--table 1]` |

Behavior rules:
- **Prokka.** Use `virus_annotate.py`. Assume `prokka` is on PATH inside the
  worker image. If a record fails Prokka (e.g. too short, no genes called),
  record the failure per-record and continue — don't fail the whole job.
- **6-frame translation.** Use `six_frame_translate.py`. For Panel B Track 5
  you also need stop-codon positions and ORF intervals — call
  `orf_finder.py` and merge its BED6 output with the 6-frame strings to
  populate the §5.4 JSON. The `+1/+2/+3/-1/-2/-3` frame label convention from
  `six_frame_translate.py` is canonical.
- **Translation table.** Default `--table 1` (standard). Do not expose this in
  the UI in v1.

### 6.3 Frameshift product playground (Panel C) — the important one

This is the part the user most cares about. PRForm's predicted peak position
is approximate (±a few nt is normal). The user wants to **slide the shift
position** and see what protein product the ribosome would produce.

**Canonical algorithm reference:**
[`annotations/prf_products.py`](./annotations/prf_products.py). It takes a
genome FASTA, gene/ORF coordinates (GFF3, BED, or TSV), and a 1-based slip
site, and emits the fusion-protein FASTA for shift cases -1, +1, -2, +2.
Read it before coding Panel C. CLI:

```
python prf_products.py -i genome.fa --gff annotations.gff3 \
    --prf-site 13468 -o products.faa [--output-tsv summary.tsv] [--table 1]
```

Server-side initial render: call this script (or import its functions) once
per selected peak using the Prokka GFF from §6.2 to seed Panel C. Live
re-translation as the user drags the marker is then pure JS over the cached
sequence — no server round-trip.

UI behavior:

1. When a peak is selected in Panel B, Panel C opens with the shift position
   pre-filled to that peak's `pos` and the shift type pre-filled to the peak's
   `type` (-1 or +1). Type is editable via a toggle.
2. The user sees:
   - **Upstream ORF context:** the in-frame ORF that *contains or immediately
     precedes* the shift position. Show its start codon, the amino acids
     translated up to (but not including) the shift position.
   - **Downstream product after shift:** treat `pos` as the last nucleotide
     of the upstream 0-frame segment (`end1` in the data-prep GFF slippage
     convention). The downstream product starts at 1-based `pos + shift + 1`
     (`pos` for `-1`, `pos + 2` for `+1`), then translates in the new frame
     until the next stop codon. Show those amino acids.
   - **Concatenated fusion product:** upstream AA + downstream AA, with a
     visual marker (color change or `|`) at the shift junction. This is what
     a wet-lab researcher actually wants to see.
3. The shift position is editable two ways: drag the marker in Panel B, or
   type a new position into a number input in Panel C. Both stay in sync.
4. Recomputation must feel instant (<100 ms). Translation is pure JS over the
   sequence — no server round-trip for repositioning.
5. A "Copy AA sequence" button. A "Reset to model prediction" button.

Edge cases to handle gracefully:
- Shift position falls outside any ORF in the relevant frame → show "no
  upstream ORF found within N nt" rather than translating garbage. Make N
  configurable in the UI (default 1000 nt upstream search window).
- Downstream translation hits no stop codon before end of record → translate
  to end and label as "no stop codon — runs to end of sequence."
- User drags marker past record boundaries → clamp.

---

## 7. Non-functional requirements

### Performance targets
- Validation + job creation: < 500 ms server time for inputs ≤ 5 MB.
- PRForm inference on a 30 kb genome: < 30 s on GPU, < 5 min on CPU. If you
  see worse than this, file an issue against PRForm — don't paper over it
  with a longer timeout.
- Results page interactive (zoom, pan, drag) at 60 fps for genomes ≤ 100 kb.
  Above that, downsample tracks for the overview and load full resolution on
  zoom-in.

### Scalability
- Public app — assume bursty traffic. The job queue must be horizontally
  scalable (Redis-backed queue or equivalent).
- Rate limit per IP: at most 5 jobs queued or running at once. Reject with
  429 + clear message above that.

### Security
- Treat every uploaded file as hostile. Validate before passing to Prokka or
  PRForm. Reject anything that doesn't parse as FASTA after gzip decompression.
- Strip control characters from FASTA headers before display.
- No code execution from user input. Prokka and PRForm both take files, not
  shell strings — never construct shell commands by string-concatenating user
  input.
- Serve user files from a sandboxed path; never let `accession_id` or `job_id`
  participate in path construction without strict allowlist validation
  (`^[A-Za-z0-9._-]+$`).
- No persistent user accounts → no auth in v1, but add CAPTCHA or proof-of-work
  on job submission to prevent abuse.

### Reliability
- A failed Prokka run does not fail the PRForm prediction. A failed PRForm
  prediction fails the job (it's the core feature).
- Worker crashes mid-job → job goes to `failed`, not stuck in `running`. Use
  a heartbeat or queue-level visibility timeout.

### Observability
- Structured logs (JSON) per job: `job_id`, stage, duration, input size, error
  if any. No PII; the FASTA itself is the only user data and should not be
  logged.
- Expose `/healthz` (liveness) and `/readyz` (model loaded + queue reachable)
  for the orchestrator.

### Browser support
- Latest two versions of Chrome, Firefox, Safari, Edge. No IE. No mobile
  layout requirement, but don't break on tablets.

---

## 8. Architecture constraints (hard requirements only)

- **Backend language: Python.** PRForm is a Python package and must be
  imported in-process by the worker. Wrapping it via subprocess is acceptable
  but slower and loses the chance to keep the model loaded.
- **Worker has GPU access optional but strongly preferred.** PyTorch with
  CUDA when available; CPU fallback otherwise.
- **Prokka must be installed** in the worker image. This is the heaviest
  dependency (~GB of databases). Document the build.
- **Storage** for job artifacts: any object store or local filesystem with a
  TTL sweeper. Artifacts are small (MBs per job) and short-lived (24 h).
- **Frontend framework: developer's choice.** Recommended: a real SPA
  framework (React/Vue/Svelte) over a server-rendered template, because the
  results page needs heavy client-side interactivity (genome browser, live
  retranslation).

Everything else — specific web framework, queue implementation, deployment
target, CSS framework — is the developer's call. Optimize for "easy to
deploy and maintain by one person."

### 8.1 Worker dependencies

The worker image must contain everything in [`environment.yml`](./environment.yml)
that the runtime path actually touches. The full env is conda-managed; build the
image from a conda/mamba base. Minimum required for the web app's runtime:

| Dependency | Purpose | Source |
|---|---|---|
| `python=3.12` | Runtime | conda-forge |
| `prform==0.1.5` | Core prediction (model + calibrator bundled) | `pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ prform==0.1.5` |
| `pytorch`, `pytorch-cuda=12.1` | Inference backend (GPU; CPU fallback works without `pytorch-cuda`) | pytorch / nvidia channels |
| `prokka` | Annotation (Panel B Track 4, Panel C seed) | bioconda |
| `biopython` | 6-frame translation, ORF finding, frameshift product computation | conda-forge |
| `bcbio-gff` | GFF parsing in `prf_products.py` | bioconda |
| `h5py` | Read PRForm's `predictions.h5` server-side to build `/results` JSON | conda-forge |
| `numpy`, `pandas` | Array + table handling | conda-forge |

Not needed at web-app runtime (training/research only): `mmseqs2`, `vclust`,
`ete3`, `ncbi-datasets-cli`, `seaborn`, `matplotlib`, `scikit-learn`,
`scipy`, `tqdm`, `ipykernel`, `torchvision`, `torchaudio`. Drop them from the
worker image to keep it small.

Reproducible build (recommended):

```bash
# 1. Conda env with system deps (Prokka + its DB, PyTorch, Biopython, h5py, ...)
mamba env create -f environment.yml -n prform-web
mamba activate prform-web

# 2. PRForm itself from TestPyPI (until it's on PyPI proper)
pip install -i https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/ \
    prform==0.1.5

# 3. Verify
python -c "from prform import PRFormPredictor; print('ok')"
prokka --version
python annotations/six_frame_translate.py --help
```

Pin `prform` exactly (`==0.1.5`). When upgrading, re-run acceptance test #2
(byte-identical CSV) before deploying.

---

## 9. Acceptance criteria

The app is ready when:

1. A new visitor can paste the bundled `phage_tyson.fasta` (run
   `prform download-examples ./examples` to get it), submit, and within 2
   minutes see a results page with all three panels populated.
2. The CSV downloaded from the UI is byte-identical to what `prform predict`
   produces locally on the same input with the same `top_k`.
3. Dragging the shift marker in Panel B updates the AA product in Panel C
   within 100 ms with no server call.
4. Submitting a 600 kb single record is rejected with a clear size-limit
   message (not a 500).
5. Submitting malformed FASTA (e.g. binary file renamed to `.fa`) is rejected
   with a clear error.
6. Two users submitting in parallel both get results; queueing/timing is
   visible in the UI.
7. Killing the worker mid-job marks the job `failed` within 60 s; it does
   not stay `running` forever.

---

## 10. Reference material

PRForm package:
- Package source and CLI: [`prform_pkg/`](./prform_pkg)
- Output schema (authoritative): [`prform_pkg/README.md`](./prform_pkg/README.md)
- Predictor entry point: `prform_pkg/prform/predictor.py` — `PRFormPredictor`
- CLI reference for flag semantics: `prform_pkg/prform/cli.py`
- Bundled example FASTAs: `prform download-examples <dir>` after install

Annotation scripts (reuse — don't rewrite):
- Prokka wrapper: [`annotations/virus_annotate.py`](./annotations/virus_annotate.py)
- 6-frame translation: [`annotations/six_frame_translate.py`](./annotations/six_frame_translate.py)
- ORF finder (NT/AA FASTA + BED6): [`annotations/orf_finder.py`](./annotations/orf_finder.py)
- Frameshift product nomination (canonical algorithm for Panel C): [`annotations/prf_products.py`](./annotations/prf_products.py)

Environment:
- Conda env spec: [`environment.yml`](./environment.yml) — full research env;
  see §8.1 for the worker-image subset.
