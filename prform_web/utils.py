from __future__ import annotations

import secrets
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy.orm import Session

from .models import Job, JobState
from .settings import get_settings


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def ensure_aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def make_public_id() -> str:
    return secrets.token_urlsafe(18).replace("-", "_")


def expires_at() -> datetime:
    return utcnow() + timedelta(hours=get_settings().result_retention_hours)


def job_url(path: str) -> str:
    settings = get_settings()
    if settings.public_api_base_url:
        return f"{settings.public_api_base_url.rstrip('/')}{path}"
    return path


def get_live_job_or_410(db: Session, job_id: str) -> Job:
    job = db.query(Job).filter(Job.public_id == job_id).one_or_none()
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if ensure_aware_utc(job.expires_at) <= utcnow() and job.state == JobState.done:
        job.state = JobState.expired
        job.stage = "expired"
        db.commit()
    if job.state == JobState.expired:
        raise HTTPException(status_code=410, detail="Job artifacts have expired.")
    return job


def remove_tree(path: str | Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
