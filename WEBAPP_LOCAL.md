# PRForm Web App Local Runbook

This repo now has a split web app:

- `prform_web/`: FastAPI API plus Celery worker. It runs in Docker for local parity with a future AWS deployment.
- `frontend/`: Next.js app intended for Vercel. It talks to the backend through `NEXT_PUBLIC_API_BASE_URL`.

## Local Backend

```bash
docker compose up --build
```

Services:

- API: `http://localhost:8000`
- API docs: `http://localhost:8000/docs`
- Postgres: `localhost:5432`
- Redis: `localhost:6379`

The backend accepts the required multipart contract:

```text
POST /api/jobs
fasta_file: optional file
fasta_text: optional string
options: JSON string, for example {"run_prokka":true,"run_six_frame":true,"top_k":3}
```

Exactly one of `fasta_file` or `fasta_text` is required.

## Local Frontend

```bash
cd frontend
npm install
cp .env.example .env.local
npm run dev
```

Open `http://localhost:3000`.

## Current Scope

Implemented:

- FASTA paste/upload job creation with server-side validation and limits.
- Async job lifecycle: `queued`, `running`, `done`, `failed`, `expired`.
- Worker imports `prform.PRFormPredictor` and writes `predictions.csv` / `predictions.h5`.
- Binary float32 track endpoint for browser rendering.
- 6-frame JSON generation through the existing annotation utilities.
- Prokka wrapper call through `annotations/virus_annotate.py`, non-fatal if Prokka fails.
- Results UI with records summary, probability tracks, downloads, and client-side frameshift product recomputation.

## Local Verification

Backend unit/API tests run in an isolated virtual environment:

```bash
python -m venv .venv-web
.venv-web\Scripts\python.exe -m pip install -r requirements-web.txt
.venv-web\Scripts\python.exe -m pytest tests/test_fasta_validation.py tests/test_web_api.py -q
```

Frontend verification:

```bash
cd frontend
npm install
npm audit --audit-level=moderate
npm run build
```

Docker configuration validation:

```bash
docker compose config --quiet
```

Note: on this Windows workstation, `docker compose build api` was attempted
after cleaning the build context and still timed out after 20 minutes while
building/downloading the conda + Prokka + PRForm runtime. No containers were
left running. The next iteration should split a fast dev backend image from
the full Prokka worker image or prebuild/cache the conda environment.

## Requirement Reflection

Covered in this local pass:

- `POST /api/jobs` accepts multipart paste or upload with JSON options.
- Server validation rejects malformed FASTA, unsafe record IDs, bad IUPAC characters, oversized records, oversized submissions, and duplicate IDs.
- Queue state exposes `queued`, `running`, `done`, `failed`, and `expired`, with progress and stage labels.
- The worker imports `prform.PRFormPredictor` in-process and writes `predictions.csv` / `predictions.h5` through the package's writer functions.
- `/results` mirrors the required payload shape, including top peaks, track URLs, annotation URLs, and downloads.
- `/tracks` returns packed little-endian float32 arrays, not large JSON arrays.
- Six-frame translation creates both `sixframe.json` for the UI and `six_frame.fasta` for downloads.
- Prokka is invoked through `annotations/virus_annotate.py` and failure is non-fatal.
- Panel C recomputes frameshift products in client-side TypeScript over the cached sequence.

Still to harden before production:

- Replace the temporary SVG track renderer with an embedded genome browser library for the full Panel B requirement.
- Add a GPU Docker build variant with CUDA PyTorch for production workers; the default local image uses CPU fallback to keep local builds smaller.
- Add AWS object storage wiring if local filesystem artifacts are not enough for deployment.
- Add CAPTCHA or proof-of-work before public launch.
- Add worker heartbeat/visibility-timeout monitoring for crash detection.
- Complete an end-to-end real-model acceptance run with `phage_tyson.fasta` once the Docker image finishes building locally.
