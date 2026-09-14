from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class JobOptions(BaseModel):
    submission_mode: Literal["predict", "annotated"] = "predict"
    run_prokka: bool = True
    run_six_frame: bool = True
    both_strands: bool = False
    top_k: int = Field(default=3, ge=1)


class CreateJobResponse(BaseModel):
    job_id: str
    status_url: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    progress: int | None
    stage: str
    error_message: str | None = None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    expires_at: datetime


class JobWarning(BaseModel):
    code: str
    message: str


class JobResultsResponse(BaseModel):
    job_id: str
    options: dict[str, Any]
    records: list[dict[str, Any]]
    downloads: dict[str, str]
    warnings: list[JobWarning] = Field(default_factory=list)
