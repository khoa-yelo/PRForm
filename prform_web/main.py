from __future__ import annotations

import json
import logging
import re
from contextlib import asynccontextmanager
from importlib.resources import files
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from .database import get_db, init_database
from .fasta import FastaRecord, parse_fasta_text, read_upload_bytes, validate_records, write_fasta
from .gff import extract_embedded_fasta_text, extract_gff_sequence_ids, validate_gff_text
from .models import Job, JobState
from .prediction import read_track_bytes
from .schemas import CreateJobResponse, JobOptions, JobResultsResponse, JobStatusResponse
from .settings import get_settings
from .tasks import process_job
from .utils import expires_at, get_live_job_or_410, job_url, make_public_id


SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")
LOGGER = logging.getLogger("uvicorn.error")
WEB_EXAMPLES = {
    "influenza-plus1": {
        "label": "Influenza PA (+1 PRF)",
        "expected": "Expected +1 PRF near nt 582",
        "path": "plus1_PRF/influenza_pax.fasta",
    },
    "khosta-minus1": {
        "label": "Khosta-2 (-1 PRF)",
        "expected": "Expected -1 PRF near nt 13,248",
        "path": "minus1_PRF/coronavirus_khosta2.fasta",
    },
    "nanovirus-no-prf": {
        "label": "Nanovirus (no PRF)",
        "expected": "Expected no PRF call",
        "path": "no_PRF/nanovirus.fasta",
    },
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.artifacts_root.mkdir(parents=True, exist_ok=True)
    settings.temp_root.mkdir(parents=True, exist_ok=True)
    init_database()
    yield


settings = get_settings()
app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.frontend_origins),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz")
def readyz() -> dict[str, str]:
    return {"status": "ok"}


def _annotation_artifact_path(output_dir: Path) -> Path | None:
    for name in ("annotation.gff", "prokka.gff"):
        path = output_dir / name
        if path.exists():
            return path
    return None


def _find_bundled_fasta_for_accessions(accession_ids: set[str]) -> tuple[str, str] | None:
    if not accession_ids:
        return None

    try:
        examples_root = files("prform._data").joinpath("examples")
    except (ModuleNotFoundError, TypeError):
        return None
    if not examples_root.is_dir():
        return None

    for path in sorted(_iter_bundled_fastas(examples_root), key=str):
        try:
            fasta_text = path.read_text(encoding="utf-8")
            fasta_ids = {record.accession_id for record in parse_fasta_text(fasta_text)}
        except ValueError:
            continue
        if accession_ids.issubset(fasta_ids):
            return path.name, fasta_text

    return None


def _find_bundled_annotation_for_records(records: list[FastaRecord]) -> tuple[str, str] | None:
    """Return a sibling curated GFF only for an exact bundled FASTA match."""
    if not records:
        return None

    submitted_sequences = {
        record.accession_id: _normalize_sequence_for_match(record.sequence)
        for record in records
    }
    if len(submitted_sequences) != len(records):
        return None

    try:
        examples_root = files("prform._data").joinpath("examples")
    except (ModuleNotFoundError, TypeError):
        return None
    if not examples_root.is_dir():
        return None

    for fasta_path in sorted(_iter_bundled_fastas(examples_root), key=str):
        try:
            bundled_records = parse_fasta_text(fasta_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            continue

        bundled_sequences = {
            record.accession_id: _normalize_sequence_for_match(record.sequence)
            for record in bundled_records
        }
        if submitted_sequences != bundled_sequences:
            continue

        for annotation_path in sorted(fasta_path.parent.iterdir(), key=str):
            if not annotation_path.is_file() or not annotation_path.name.lower().endswith((".gff", ".gff3")):
                continue
            try:
                annotation_text = annotation_path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            if set(submitted_sequences).issubset(extract_gff_sequence_ids(annotation_text)):
                return annotation_path.name, annotation_text

    return None


def _normalize_sequence_for_match(sequence: str) -> str:
    return "".join(sequence.split()).upper().replace("U", "T")


def _iter_bundled_fastas(directory):
    for path in directory.iterdir():
        if path.is_dir():
            yield from _iter_bundled_fastas(path)
        elif path.name.lower().endswith(".fasta"):
            yield path


def _load_web_example(example_id: str) -> tuple[dict[str, str], str] | None:
    """Return one intentionally public, bundled FASTA example for the web UI."""
    example = WEB_EXAMPLES.get(example_id)
    if example is None:
        return None

    try:
        path = files("prform._data").joinpath("examples", *example["path"].split("/"))
        fasta_text = path.read_text(encoding="utf-8")
    except (ModuleNotFoundError, OSError, TypeError, UnicodeError):
        return None
    return example, fasta_text


@app.get("/api/examples/{example_id}")
def get_web_example(example_id: str) -> dict[str, str]:
    bundled_example = _load_web_example(example_id)
    if bundled_example is None:
        raise HTTPException(status_code=404, detail="Bundled example not found.")
    example, fasta_text = bundled_example
    return {
        "id": example_id,
        "label": example["label"],
        "expected": example["expected"],
        "fasta_text": fasta_text,
    }


@app.post("/api/jobs", response_model=CreateJobResponse)
async def create_job(
    request: Request,
    db: Session = Depends(get_db),
    fasta_file: Annotated[UploadFile | None, File()] = None,
    fasta_text: Annotated[str | None, Form()] = None,
    annotation_file: Annotated[UploadFile | None, File()] = None,
    options: Annotated[str, Form()] = "{}",
) -> CreateJobResponse:
    try:
        parsed_options = JobOptions.model_validate_json(options)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid options JSON.") from exc

    annotation_name: str | None = None
    annotation_text: str | None = None
    if annotation_file is not None:
        annotation_name = Path(annotation_file.filename or "annotation.gff").name
        if not annotation_name.lower().endswith((".gff", ".gff3", ".txt", ".gff.gz", ".gff3.gz")):
            raise HTTPException(status_code=400, detail="Unsupported annotation file extension.")
        try:
            annotation_text = read_upload_bytes(
                annotation_name,
                await annotation_file.read(),
                settings.max_upload_bytes,
                label="annotation file",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if fasta_file is not None and fasta_text:
        raise HTTPException(status_code=400, detail="Provide at most one FASTA input.")

    submission_mode = parsed_options.submission_mode
    if submission_mode == "predict":
        if fasta_file is None and not fasta_text:
            raise HTTPException(status_code=400, detail="Predict mode requires one FASTA input.")
        if fasta_file is not None:
            filename = Path(fasta_file.filename or "upload.fasta").name
            if not filename.lower().endswith((".fasta", ".fa", ".fna", ".txt", ".fasta.gz", ".fa.gz")):
                raise HTTPException(status_code=400, detail="Unsupported FASTA file extension.")
            try:
                text = read_upload_bytes(filename, await fasta_file.read(), settings.max_upload_bytes)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            filename = "pasted.fasta"
            raw_text = fasta_text or ""
            if len(raw_text.encode("utf-8")) > settings.max_upload_bytes:
                raise HTTPException(status_code=400, detail="Pasted FASTA exceeds the 20 MB raw upload limit.")
            text = raw_text
    else:
        if annotation_text is None:
            raise HTTPException(status_code=400, detail="Curated annotation mode requires a GFF upload.")
        if fasta_file is not None:
            filename = Path(fasta_file.filename or "upload.fasta").name
            if not filename.lower().endswith((".fasta", ".fa", ".fna", ".txt", ".fasta.gz", ".fa.gz")):
                raise HTTPException(status_code=400, detail="Unsupported FASTA file extension.")
            try:
                text = read_upload_bytes(filename, await fasta_file.read(), settings.max_upload_bytes)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        elif fasta_text:
            filename = "pasted.fasta"
            if len(fasta_text.encode("utf-8")) > settings.max_upload_bytes:
                raise HTTPException(status_code=400, detail="Pasted FASTA exceeds the 20 MB raw upload limit.")
            text = fasta_text
        else:
            embedded_fasta = extract_embedded_fasta_text(annotation_text)
            if embedded_fasta is not None:
                filename = f"{Path(annotation_name or 'annotation').stem}.embedded.fasta"
                text = embedded_fasta
            else:
                bundled_fasta = _find_bundled_fasta_for_accessions(extract_gff_sequence_ids(annotation_text))
                if bundled_fasta is None:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "This annotation GFF does not include an embedded FASTA section, "
                            "and no bundled matching FASTA was found; upload the matching FASTA as well."
                        ),
                    )
                filename, text = bundled_fasta

    try:
        records = parse_fasta_text(text)
        validate_records(
            records,
            max_records=settings.max_records,
            max_record_bases=settings.max_record_bases,
            max_total_bases=settings.max_total_bases,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    annotation_source = "uploaded" if annotation_text is not None else "none"
    if submission_mode == "predict" and annotation_text is None:
        bundled_annotation = _find_bundled_annotation_for_records(records)
        if bundled_annotation is not None:
            annotation_name, annotation_text = bundled_annotation
            annotation_source = "bundled"

    client_ip = request.client.host if request.client else "unknown"
    active_count = (
        db.query(Job)
        .filter(Job.client_ip == client_ip, Job.state.in_([JobState.queued, JobState.running]))
        .count()
    )
    if active_count >= 5:
        raise HTTPException(status_code=429, detail="This IP already has 5 queued or running jobs.")

    public_id = make_public_id()
    output_dir = settings.artifacts_root / public_id
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path = output_dir / "input.fasta"
    write_fasta(records, input_path)

    if annotation_text is not None:
        try:
            validate_gff_text(annotation_text, accession_ids={record.accession_id for record in records})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        (output_dir / "annotation.gff").write_text(annotation_text, encoding="utf-8")

    effective_options = parsed_options.model_copy(
        update={
            "run_prokka": parsed_options.run_prokka and annotation_text is None and submission_mode == "predict",
            # More candidates than positions would only allocate empty peaks.
            "top_k": min(parsed_options.top_k, max(record.length for record in records)),
        }
    )

    job = Job(
        public_id=public_id,
        state=JobState.queued,
        stage="queued",
        progress=0,
        options=effective_options.model_dump(),
        input_filename=filename,
        input_path=str(input_path),
        output_dir=str(output_dir),
        client_ip=client_ip,
        run_prokka=effective_options.run_prokka,
        run_six_frame=effective_options.run_six_frame,
        top_k=effective_options.top_k,
        expires_at=expires_at(),
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    LOGGER.info(
        "Job created public_id=%s input_filename=%s records=%s total_bases=%s annotation_source=%s options=%s",
        job.public_id,
        filename,
        ",".join(f"{record.accession_id}:{record.length}" for record in records),
        sum(record.length for record in records),
        annotation_source,
        json.dumps(effective_options.model_dump(), sort_keys=True),
    )
    process_job.delay(job.id)
    return CreateJobResponse(job_id=job.public_id, status_url=job_url(f"/api/jobs/{job.public_id}"))


@app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(job_id: str, db: Session = Depends(get_db)) -> JobStatusResponse:
    job = get_live_job_or_410(db, job_id)
    return JobStatusResponse(
        job_id=job.public_id,
        status=job.state.value,
        progress=job.progress,
        stage=job.stage,
        error_message=job.error_message,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        expires_at=job.expires_at,
    )


@app.get("/api/jobs/{job_id}/results", response_model=JobResultsResponse)
def get_job_results(job_id: str, db: Session = Depends(get_db)) -> JobResultsResponse:
    job = get_live_job_or_410(db, job_id)
    if job.state != JobState.done:
        raise HTTPException(status_code=409, detail="Results are not ready yet.")
    path = Path(job.output_dir) / "results.json"
    return JobResultsResponse.model_validate_json(path.read_text(encoding="utf-8"))


@app.get("/api/jobs/{job_id}/records/{accession_id}/tracks")
def get_record_tracks(job_id: str, accession_id: str, db: Session = Depends(get_db)) -> Response:
    if not SAFE_ID.match(accession_id):
        raise HTTPException(status_code=400, detail="Invalid record id.")
    job = get_live_job_or_410(db, job_id)
    if job.state != JobState.done:
        raise HTTPException(status_code=409, detail="Results are not ready yet.")
    try:
        body, length = read_track_bytes(Path(job.output_dir) / "predictions.h5", accession_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail="Record tracks not found.") from exc
    return Response(
        content=body,
        media_type="application/octet-stream",
        headers={
            "X-Track-Order": "no_prf,minus1_prf,plus1_prf",
            "X-Track-Dtype": "float32-little-endian",
            "X-Track-Length": str(length),
        },
    )


@app.get("/api/jobs/{job_id}/records/{accession_id}/sequence")
def get_record_sequence(job_id: str, accession_id: str, db: Session = Depends(get_db)) -> dict[str, str | int]:
    if not SAFE_ID.match(accession_id):
        raise HTTPException(status_code=400, detail="Invalid record id.")
    job = get_live_job_or_410(db, job_id)
    for record in parse_fasta_text(Path(job.input_path).read_text(encoding="utf-8")):
        if record.accession_id == accession_id:
            return {"accession_id": accession_id, "sequence": record.sequence.upper(), "length": record.length}
    raise HTTPException(status_code=404, detail="Record sequence not found.")


@app.get("/api/jobs/{job_id}/records/{accession_id}/sixframe.json")
def get_six_frame(job_id: str, accession_id: str, db: Session = Depends(get_db)) -> dict:
    if not SAFE_ID.match(accession_id):
        raise HTTPException(status_code=400, detail="Invalid record id.")
    job = get_live_job_or_410(db, job_id)
    path = Path(job.output_dir) / "sixframe.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Six-frame annotation was not generated.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    record_payload = payload.get("records", {}).get(accession_id)
    if record_payload is None:
        raise HTTPException(status_code=404, detail="Six-frame record not found.")
    return record_payload


@app.get("/api/jobs/{job_id}/records/{accession_id}/annotation.gff")
def get_annotation_gff(job_id: str, accession_id: str, db: Session = Depends(get_db)):
    if not SAFE_ID.match(accession_id):
        raise HTTPException(status_code=400, detail="Invalid record id.")
    job = get_live_job_or_410(db, job_id)
    path = _annotation_artifact_path(Path(job.output_dir))
    if path is None:
        raise HTTPException(status_code=404, detail="Annotation file was not generated.")
    return FileResponse(path, media_type="text/plain", filename="annotation.gff")


@app.get("/api/jobs/{job_id}/records/{accession_id}/prokka.gff")
def get_prokka_gff(job_id: str, accession_id: str, db: Session = Depends(get_db)):
    return get_annotation_gff(job_id, accession_id, db)


@app.get("/api/jobs/{job_id}/{artifact_name}")
def download_artifact(job_id: str, artifact_name: str, db: Session = Depends(get_db)):
    allowed = {
        "predictions.csv": "text/csv",
        "predictions.h5": "application/x-hdf5",
        "bundle.zip": "application/zip",
        "annotation.gff": "text/plain",
        "prokka.gff": "text/plain",
        "six_frame.fasta": "text/plain",
        "sixframe.json": "application/json",
    }
    if artifact_name not in allowed:
        raise HTTPException(status_code=404, detail="Artifact not found.")
    job = get_live_job_or_410(db, job_id)
    if job.state != JobState.done:
        raise HTTPException(status_code=409, detail="Results are not ready yet.")
    if artifact_name in {"annotation.gff", "prokka.gff"}:
        path = _annotation_artifact_path(Path(job.output_dir))
    else:
        path = Path(job.output_dir) / artifact_name
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return FileResponse(path, media_type=allowed[artifact_name], filename=artifact_name)
