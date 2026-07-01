from __future__ import annotations

from celery import Celery

from .settings import get_settings

settings = get_settings()

celery_app = Celery("prform_web", broker=settings.celery_broker_url, backend=settings.celery_result_backend)
celery_app.conf.update(
    task_always_eager=settings.task_always_eager,
    task_track_started=True,
    timezone="UTC",
    beat_schedule={
        "expire-prform-jobs": {
            "task": "prform_web.tasks.expire_jobs",
            "schedule": 3600.0,
        }
    },
)
celery_app.autodiscover_tasks(["prform_web"])

