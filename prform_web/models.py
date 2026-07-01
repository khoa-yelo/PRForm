from __future__ import annotations

import enum
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import JSON, Boolean, Column, DateTime, Enum, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class JobState(str, enum.Enum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"
    expired = "expired"


class Job(Base):
    __tablename__ = "jobs"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid4()))
    public_id = Column(String(32), nullable=False, unique=True, index=True)
    state = Column(Enum(JobState, native_enum=False), nullable=False, default=JobState.queued, index=True)
    stage = Column(String(64), nullable=False, default="queued")
    progress = Column(Integer, nullable=True)
    error_message = Column(Text, nullable=True)
    options = Column(JSON, nullable=False)
    input_filename = Column(String(255), nullable=False)
    input_path = Column(String(1024), nullable=False)
    output_dir = Column(String(1024), nullable=False)
    client_ip = Column(String(128), nullable=False, index=True)
    run_prokka = Column(Boolean, nullable=False, default=True)
    run_six_frame = Column(Boolean, nullable=False, default=True)
    top_k = Column(Integer, nullable=False, default=3)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    expires_at = Column(DateTime(timezone=True), nullable=False)
