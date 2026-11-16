"""Job orchestration tests using temporary placeholders and mocked tools only."""
from __future__ import annotations

import tempfile
import unittest
import zipfile
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from prform_web.main import download_artifact, get_job_results, get_job_status
from prform_web.models import JobState, utcnow
from prform_web.schemas import JobResultsResponse
from prform_web.tasks import process_job


class AnnotationJobOutcomeTests(unittest.TestCase):
    def run_synthetic_job(self, root: Path, *, outcome="failure", requested=True, uploaded=False, seed=None):
        output_dir = root / "synthetic-job"
        output_dir.mkdir()
        if uploaded:
            (output_dir / "annotation.gff").write_text("synthetic uploaded annotation\n", encoding="utf-8")
        now = utcnow()
        job = SimpleNamespace(
            id="synthetic-id", public_id="synthetic-job", output_dir=str(output_dir),
            input_path=str(root / "never-read-input"), input_filename="synthetic-placeholder",
            state=JobState.queued, stage="queued", progress=0, error_message=None,
            options={"run_prokka": requested, "run_six_frame": False, "submission_mode": "predict"},
            run_prokka=requested, run_six_frame=False, top_k=3,
            created_at=now, started_at=None, completed_at=None, expires_at=now + timedelta(days=1),
        )
        db = MagicMock()
        db.get.return_value = job

        def predict(*args, **kwargs):
            (output_dir / "predictions.csv").write_text("synthetic prediction placeholder\n", encoding="utf-8")
            return []

        def annotate(_input, directory, _threads):
            directory.mkdir()
            (directory / "prokka_output.txt").write_text("synthetic original tool output\n", encoding="utf-8")
            if isinstance(outcome, Exception):
                raise outcome
            if outcome == "success":
                artifact = directory / "prokka.gff"
                artifact.write_text("synthetic annotation placeholder\n", encoding="utf-8")
                return artifact
            (directory / "prokka_error.txt").write_text("synthetic annotation failure\n", encoding="utf-8")
            return None

        with (
            patch("prform_web.tasks.SessionLocal", return_value=db),
            patch("prform_web.tasks.get_settings", return_value=SimpleNamespace(prokka_threads=1)),
            patch("prform_web.tasks.run_prform", side_effect=predict),
            patch("prform_web.tasks.run_prokka_annotation", side_effect=annotate) as annotation,
            patch("prform_web.tasks.seed_prf_products", side_effect=seed),
            patch("prform_web.tasks.build_six_frame_json") as six_frame,
            patch("prform_web.tasks.LOGGER"),
        ):
            process_job.run(job.id)
        six_frame.assert_not_called()
        if requested and not uploaded:
            annotation.assert_called_once()
        else:
            annotation.assert_not_called()
        return job, output_dir

    def test_annotation_failure_is_visible_and_predictions_and_diagnostics_are_downloadable(self):
        for outcome in ("failure", RuntimeError("synthetic unexpected annotation failure")):
            with self.subTest(outcome=str(outcome)), tempfile.TemporaryDirectory() as tmp:
                job, output_dir = self.run_synthetic_job(Path(tmp), outcome=outcome)
                self.assertEqual(job.state, JobState.done)
                self.assertEqual(job.stage, "predictions completed; annotation failed")
                self.assertIn("Prokka annotation failed", job.error_message)
                self.assertFalse((output_dir / "annotation.gff").exists())
                with patch("prform_web.main.get_live_job_or_410", return_value=job):
                    status = get_job_status(job.public_id, MagicMock())
                    results = get_job_results(job.public_id, MagicMock())
                    log = download_artifact(job.public_id, "annotation.log", MagicMock())
                    predictions = download_artifact(job.public_id, "predictions.csv", MagicMock())
                self.assertEqual(status.error_message, job.error_message)
                self.assertEqual(results.warnings[0].code, "annotation_failed")
                self.assertEqual(results.warnings[0].message, job.error_message)
                self.assertNotIn("annotation_gff", results.downloads)
                self.assertTrue(results.downloads["annotation_log"].endswith("/annotation.log"))
                self.assertEqual(Path(log.path), output_dir / "annotation.log")
                self.assertEqual(Path(predictions.path).read_text(encoding="utf-8"), "synthetic prediction placeholder\n")
                log_text = Path(log.path).read_text(encoding="utf-8")
                self.assertIn("synthetic original tool output", log_text)
                self.assertIn("synthetic unexpected annotation failure" if isinstance(outcome, Exception) else "synthetic annotation failure", log_text)
                self.assertTrue((output_dir / "prokka" / "prokka_output.txt").exists())
                with zipfile.ZipFile(output_dir / "bundle.zip") as archive:
                    self.assertIn("predictions.csv", archive.namelist())
                    self.assertIn("annotation.log", archive.namelist())
                    self.assertNotIn("annotation.gff", archive.namelist())

    def test_bundle_contains_the_product_files_named_by_the_manifest(self):
        def seed(_fasta, _gff, output_dir, *_args):
            (output_dir / "products").mkdir()
            (output_dir / "products" / "synthetic_9_products.faa").write_text(">synthetic placeholder\nM\n", encoding="utf-8")
            (output_dir / "prf_products_manifest.json").write_text("{}", encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            _job, output_dir = self.run_synthetic_job(Path(tmp), outcome="success", uploaded=True, seed=seed)
            with zipfile.ZipFile(output_dir / "bundle.zip") as archive:
                self.assertIn("prf_products_manifest.json", archive.namelist())
                self.assertIn("products/synthetic_9_products.faa", archive.namelist())

    def test_success_disabled_and_uploaded_annotation_do_not_report_failure(self):
        for requested, uploaded in ((True, False), (False, False), (True, True)):
            with self.subTest(requested=requested, uploaded=uploaded), tempfile.TemporaryDirectory() as tmp:
                job, output_dir = self.run_synthetic_job(
                    Path(tmp), outcome="success", requested=requested, uploaded=uploaded
                )
                results = JobResultsResponse.model_validate_json((output_dir / "results.json").read_text(encoding="utf-8"))
                self.assertEqual(job.stage, "done")
                self.assertIsNone(job.error_message)
                self.assertEqual(results.warnings, [])
                self.assertEqual("annotation_gff" in results.downloads, requested or uploaded)
                self.assertEqual("annotation_log" in results.downloads, requested and not uploaded)

    def test_legacy_result_payload_remains_readable_without_warning_metadata(self):
        result = JobResultsResponse(job_id="synthetic-legacy", options={}, records=[], downloads={})
        self.assertEqual(result.warnings, [])


if __name__ == "__main__":
    unittest.main()
