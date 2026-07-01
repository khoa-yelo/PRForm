from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    app_name: str
    base_dir: Path
    database_url: str
    celery_broker_url: str
    celery_result_backend: str
    task_always_eager: bool
    artifacts_root: Path
    temp_root: Path
    public_api_base_url: str | None
    frontend_origins: tuple[str, ...]
    max_records: int
    max_record_bases: int
    max_total_bases: int
    max_upload_bytes: int
    result_retention_hours: int
    top_k_default: int
    prokka_threads: int


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    base_dir = Path(__file__).resolve().parents[1]
    redis_url = os.getenv("REDIS_URL", "redis://redis:6379/0")
    return Settings(
        app_name=os.getenv("APP_NAME", "PRForm Web"),
        base_dir=base_dir,
        database_url=os.getenv("DATABASE_URL", f"sqlite:///{(base_dir / 'var' / 'prform_web.db').as_posix()}"),
        celery_broker_url=os.getenv("CELERY_BROKER_URL", redis_url),
        celery_result_backend=os.getenv("CELERY_RESULT_BACKEND", os.getenv("REDIS_RESULT_URL", "redis://redis:6379/1")),
        task_always_eager=os.getenv("CELERY_TASK_ALWAYS_EAGER", "false").lower() == "true",
        artifacts_root=Path(os.getenv("ARTIFACTS_ROOT", base_dir / "var" / "artifacts")),
        temp_root=Path(os.getenv("TEMP_ROOT", base_dir / "var" / "tmp")),
        public_api_base_url=os.getenv("PUBLIC_API_BASE_URL"),
        frontend_origins=tuple(
            origin.strip()
            for origin in os.getenv("FRONTEND_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
            if origin.strip()
        ),
        max_records=int(os.getenv("MAX_RECORDS", "20")),
        max_record_bases=int(os.getenv("MAX_RECORD_BASES", "500000")),
        max_total_bases=int(os.getenv("MAX_TOTAL_BASES", "2000000")),
        max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", str(20 * 1024 * 1024))),
        result_retention_hours=int(os.getenv("RESULT_RETENTION_HOURS", "24")),
        top_k_default=int(os.getenv("TOP_K_DEFAULT", "3")),
        prokka_threads=int(os.getenv("PROKKA_THREADS", "2")),
    )


def clear_settings_cache() -> None:
    get_settings.cache_clear()

