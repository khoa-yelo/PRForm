from __future__ import annotations

import math
import json
import shutil
import traceback
import zipfile
from pathlib import Path

from celery.utils.log import get_task_logger
from sqlalchemy.orm import Session

from .annotations import apply_annotated_prf_sites, build_six_frame_json, run_prokka_annotation, seed_prf_products
from .celery_app import celery_app
from .database import SessionLocal
from .models import Job, JobState, utcnow
from .prediction import _write_csv, _write_profiles_h5, build_results, run_prform, write_results_json
from .settings import get_settings
from .utils import remove_tree


LOGGER = get_task_logger(__name__)
ANNOTATION_FAILURE_MESSAGE = (
    "Prokka annotation failed. Predictions are available, but annotation was not completed. "
    "See the annotation log for details."
)


def _write_annotation_log(prokka_dir: Path, destination: Path) -> None:
    """Collect only diagnostic files, keeping the original attempt files intact."""
    parts = []
    for relative_name in (
        "prokka_output.txt", "prokka_error.txt", "prokka.log",
        "metagenome-prokka/prokka_output.txt", "metagenome-prokka/prokka_compat_error.txt",
        "metagenome-prokka/prokka.log",
    ):
        source = prokka_dir / relative_name
        if source.is_file():
            parts.append(f"--- {relative_name} ---\n{source.read_text(encoding='utf-8', errors='replace')}\n")
    destination.write_text(
        "\n".join(parts) or "No annotation diagnostics were generated.\n", encoding="utf-8"
    )


def _renamed_record_notices(output_dir: Path) -> list[dict[str, str]]:
    """Tell the user which submitted record names were changed to link-safe names."""
    path = output_dir / "renamed_records.json"
    if not path.exists():
        return []
    renamed = json.loads(path.read_text(encoding="utf-8"))
    pairs = "; ".join(f"{item['original']} → {item['renamed']}" for item in renamed[:5])
    more = f" and {len(renamed) - 5} more" if len(renamed) > 5 else ""
    return [{
        "code": "records_renamed",
        "message": f"Some record names contained characters that cannot be used in links, so they were renamed: {pairs}{more}.",
    }]


def _set_status(db: Session, job: Job, state: JobState, stage: str, progress: int | None) -> None:
    job.state = state
    job.stage = stage
    job.progress = progress
    if state == JobState.running and job.started_at is None:
        job.started_at = utcnow()
    db.commit()
    LOGGER.info(
        "Job status public_id=%s state=%s stage=%s progress=%s",
        job.public_id,
        state.value,
        stage,
        progress,
    )


def _format_probability(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "nan"
    if math.isnan(number) or math.isinf(number):
        return "nan"
    return f"{number:.6f}"


def _file_size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def _log_job_start(job: Job, fasta_path: Path, output_dir: Path) -> None:
    LOGGER.info(
        "Job started public_id=%s input_filename=%s input_path=%s input_bytes=%s output_dir=%s options=%s",
        job.public_id,
        job.input_filename,
        fasta_path,
        _file_size(fasta_path),
        output_dir,
        json.dumps(job.options, sort_keys=True),
    )


def _log_prediction_summary(records: list[dict[str, object]], *, phase: str) -> None:
    LOGGER.info("Prediction completed phase=%s record_count=%s", phase, len(records))
    for record in records:
        top = record.get("top", [])
        top_count = len(top) if isinstance(top, list) else 0
        valid_top_count = 0
        LOGGER.info(
            "Prediction record phase=%s accession=%s length=%s sequence_prob=%s top_count=%s",
            phase,
            record.get("accession_id"),
            record.get("length"),
            _format_probability(record.get("sequence_prob")),
            top_count,
        )

        if not isinstance(top, list):
            continue
        for rank, peak in enumerate(top, start=1):
            if not isinstance(peak, dict):
                continue
            try:
                pos = int(peak.get("pos", -1))
            except (TypeError, ValueError):
                pos = -1
            valid = pos >= 1
            if valid:
                valid_top_count += 1
            LOGGER.info(
                (
                    "Prediction peak accession=%s rank=%s valid=%s pos=%s type=%s prob=%s "
                    "flank_minus1=%s flank_plus1=%s source=%s phase=%s"
                ),
                record.get("accession_id"),
                rank,
                valid,
                pos if valid else "none",
                peak.get("type", 0),
                _format_probability(peak.get("prob")),
                _format_probability(peak.get("flank_minus1")),
                _format_probability(peak.get("flank_plus1")),
                peak.get("source", "model"),
                phase,
            )
        LOGGER.info(
            "Prediction record summary phase=%s accession=%s valid_top_peaks=%s sequence_prob=%s",
            phase,
            record.get("accession_id"),
            valid_top_count,
            _format_probability(record.get("sequence_prob")),
        )


def _log_result_payload(payload: dict[str, object], output_dir: Path) -> None:
    records = payload.get("records", [])
    downloads = payload.get("downloads", {})
    record_count = len(records) if isinstance(records, list) else 0
    download_count = len(downloads) if isinstance(downloads, dict) else 0
    LOGGER.info(
        "Result payload public_id=%s record_count=%s download_count=%s",
        payload.get("job_id"),
        record_count,
        download_count,
    )
    if isinstance(downloads, dict):
        for key, url in sorted(downloads.items()):
            artifact_name = str(url).rstrip("/").rsplit("/", 1)[-1]
            artifact_path = output_dir / artifact_name
            LOGGER.info(
                "Result artifact public_id=%s key=%s url=%s exists=%s bytes=%s",
                payload.get("job_id"),
                key,
                url,
                artifact_path.exists(),
                _file_size(artifact_path),
            )


@celery_app.task(name="prform_web.tasks.process_job")
def process_job(job_id: str) -> None:
    settings = get_settings()
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if job is None:
            return
        output_dir = Path(job.output_dir)
        fasta_path = Path(job.input_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        _log_job_start(job, fasta_path, output_dir)

        _set_status(db, job, JobState.running, "running prform", 30)
        records = run_prform(
            fasta_path,
            output_dir,
            job.top_k,
            both_strands=bool(job.options.get("both_strands", False)),
        )
        _log_prediction_summary(records, phase="model")

        warnings: list[dict[str, str]] = []
        annotation_gff = output_dir / "annotation.gff" if (output_dir / "annotation.gff").exists() else None
        if annotation_gff is not None:
            _set_status(db, job, JobState.running, "using uploaded annotation", 60)
            if job.options.get("submission_mode") == "annotated" and apply_annotated_prf_sites(records, annotation_gff, job.top_k):
                _write_csv(records, output_dir / "predictions.csv", job.top_k)
                _write_profiles_h5(records, output_dir / "predictions.h5", job.top_k)
                LOGGER.info(
                    "Annotated PRF sites applied public_id=%s annotation_gff=%s bytes=%s",
                    job.public_id,
                    annotation_gff,
                    _file_size(annotation_gff),
                )
                _log_prediction_summary(records, phase="annotation_override")
            else:
                LOGGER.info(
                    "Uploaded annotation retained public_id=%s annotation_gff=%s bytes=%s annotated_override=%s",
                    job.public_id,
                    annotation_gff,
                    _file_size(annotation_gff),
                    False,
                )
        elif job.run_prokka:
            _set_status(db, job, JobState.running, "running prokka", 60)
            prokka_dir = output_dir / "prokka"
            try:
                prokka_gff = run_prokka_annotation(fasta_path, prokka_dir, settings.prokka_threads)
            except Exception:
                # Annotation is a separate step: keep completed predictions and
                # preserve the exception without presenting it as full success.
                prokka_dir.mkdir(parents=True, exist_ok=True)
                with (prokka_dir / "prokka_error.txt").open("a", encoding="utf-8") as handle:
                    handle.write("\n" + traceback.format_exc())
                LOGGER.exception("Prokka annotation failed public_id=%s", job.public_id)
                prokka_gff = None
            _write_annotation_log(prokka_dir, output_dir / "annotation.log")
            if prokka_gff is not None:
                annotation_gff = output_dir / "annotation.gff"
                shutil.copy2(prokka_gff, annotation_gff)
                LOGGER.info(
                    "Prokka annotation generated public_id=%s source_gff=%s annotation_gff=%s bytes=%s",
                    job.public_id,
                    prokka_gff,
                    annotation_gff,
                    _file_size(annotation_gff),
                )
            else:
                warnings.append({"code": "annotation_failed", "message": ANNOTATION_FAILURE_MESSAGE})
                LOGGER.warning("Prokka annotation failed; keeping predictions public_id=%s", job.public_id)
        else:
            LOGGER.info("Annotation step skipped public_id=%s run_prokka=%s", job.public_id, job.run_prokka)

        if job.run_six_frame:
            _set_status(db, job, JobState.running, "generating six-frame translation", 75)
            build_six_frame_json(fasta_path, output_dir)
            LOGGER.info(
                "Six-frame translation generated public_id=%s fasta_exists=%s fasta_bytes=%s json_exists=%s json_bytes=%s",
                job.public_id,
                (output_dir / "six_frame.fasta").exists(),
                _file_size(output_dir / "six_frame.fasta"),
                (output_dir / "sixframe.json").exists(),
                _file_size(output_dir / "sixframe.json"),
            )
        else:
            LOGGER.info("Six-frame translation skipped public_id=%s", job.public_id)

        _set_status(db, job, JobState.running, "packaging results", 90)
        peaks_by_record = {record["accession_id"]: record["top"] for record in records}
        strands_by_record = {
            record["accession_id"]: "-" if record.get("strand") == "-" else "+"
            for record in records
        }
        seed_prf_products(
            fasta_path,
            annotation_gff,
            output_dir,
            peaks_by_record,
            strands_by_record,
        )
        LOGGER.info(
            "PRF product artifacts prepared public_id=%s manifest_exists=%s manifest_bytes=%s",
            job.public_id,
            (output_dir / "prf_products_manifest.json").exists(),
            _file_size(output_dir / "prf_products_manifest.json"),
        )

        payload = {
            "job_id": job.public_id,
            "options": job.options,
            "records": build_results(records, job.public_id),
            "warnings": warnings + _renamed_record_notices(output_dir),
            "downloads": {
                "csv": f"/api/jobs/{job.public_id}/predictions.csv",
                "h5": f"/api/jobs/{job.public_id}/predictions.h5",
                "bundle": f"/api/jobs/{job.public_id}/bundle.zip",
            },
        }
        if annotation_gff is not None:
            payload["downloads"]["annotation_gff"] = f"/api/jobs/{job.public_id}/annotation.gff"
        if (output_dir / "annotation.log").exists():
            payload["downloads"]["annotation_log"] = f"/api/jobs/{job.public_id}/annotation.log"
        if (output_dir / "six_frame.fasta").exists():
            payload["downloads"]["six_frame"] = f"/api/jobs/{job.public_id}/six_frame.fasta"

        write_results_json(output_dir, payload)
        with zipfile.ZipFile(output_dir / "bundle.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
            bundle_members: list[str] = []
            for name in [
                "predictions.csv",
                "predictions.h5",
                "annotation.gff",
                "annotation.log",
                "six_frame.fasta",
                "sixframe.json",
                "prf_products_manifest.json",
                "renamed_records.json",
            ]:
                path = output_dir / name
                if path.exists():
                    archive.write(path, arcname=name)
                    bundle_members.append(name)
            # The manifest names these hypothetical fusion products.
            for path in sorted((output_dir / "products").glob("*")):
                if path.is_file():
                    arcname = f"products/{path.name}"
                    archive.write(path, arcname=arcname)
                    bundle_members.append(arcname)
        LOGGER.info(
            "Bundle written public_id=%s members=%s bytes=%s",
            job.public_id,
            ",".join(bundle_members),
            _file_size(output_dir / "bundle.zip"),
        )
        _log_result_payload(payload, output_dir)

        job.state = JobState.done
        job.stage = "predictions completed; annotation failed" if warnings else "done"
        job.progress = 100
        job.completed_at = utcnow()
        job.error_message = ANNOTATION_FAILURE_MESSAGE if warnings else None
        db.commit()
        LOGGER.info(
            "Job completed public_id=%s state=%s progress=%s results_json_bytes=%s",
            job.public_id,
            job.state.value,
            job.progress,
            _file_size(output_dir / "results.json"),
        )
    except Exception as exc:
        job = db.get(Job, job_id)
        if job is not None:
            LOGGER.exception("Job failed public_id=%s stage=%s", job.public_id, job.stage)
            job.state = JobState.failed
            job.stage = "failed"
            job.progress = None
            job.error_message = str(exc) if isinstance(exc, ValueError) else "Prediction failed during processing."
            job.completed_at = utcnow()
            db.commit()
        else:
            LOGGER.exception("Job failed before database row could be loaded job_id=%s", job_id)
        raise
    finally:
        db.close()


@celery_app.task(name="prform_web.tasks.expire_jobs")
def expire_jobs() -> None:
    db = SessionLocal()
    try:
        now = utcnow()
        jobs = db.query(Job).filter(Job.expires_at <= now, Job.state != JobState.expired).all()
        if jobs:
            LOGGER.info("Expiring jobs count=%s", len(jobs))
        for job in jobs:
            LOGGER.info(
                "Job expired public_id=%s previous_state=%s output_dir=%s",
                job.public_id,
                job.state.value,
                job.output_dir,
            )
            job.state = JobState.expired
            job.stage = "expired"
            remove_tree(job.output_dir)
            try:
                Path(job.input_path).unlink(missing_ok=True)
            except OSError:
                pass
        db.commit()
    finally:
        db.close()
