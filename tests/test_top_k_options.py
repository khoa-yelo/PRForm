import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from pydantic import ValidationError
from starlette.requests import Request

from prform_web.main import create_job
from prform_web.schemas import JobOptions


class TopKOptionsTests(unittest.IsolatedAsyncioTestCase):
    def test_positive_counts_have_no_fixed_cap(self):
        self.assertEqual(JobOptions().top_k, 3)
        for count in (1, 11, 100, 1000, 10**20):
            with self.subTest(count=count):
                self.assertEqual(JobOptions(top_k=count).top_k, count)

    def test_invalid_counts_are_rejected(self):
        for count in (0, -1, 1.5, "Infinity"):
            with self.subTest(count=count), self.assertRaises(ValidationError):
                JobOptions(top_k=count)

    async def test_submission_bounds_count_before_storage_and_queueing(self):
        for requested, expected in ((12, 12), (10**20, 20)):
            with self.subTest(requested=requested), tempfile.TemporaryDirectory() as tmp:
                db = MagicMock()
                db.query.return_value.filter.return_value.count.return_value = 0
                request = Request({"type": "http", "client": ("127.0.0.1", 12345)})
                with (
                    patch("prform_web.main.settings") as settings,
                    patch("prform_web.main._find_bundled_annotation_for_records", return_value=None),
                    patch("prform_web.main.process_job.delay") as enqueue,
                ):
                    settings.artifacts_root = Path(tmp)
                    settings.max_upload_bytes = 10000
                    settings.max_records = 10
                    settings.max_record_bases = 1000
                    settings.max_total_bases = 1000
                    await create_job(
                        request=request,
                        db=db,
                        fasta_text=">synthetic\n" + "ACGT" * 5,
                        options=json.dumps({"top_k": requested, "run_prokka": False, "run_six_frame": False}),
                    )
                job = db.add.call_args.args[0]
                self.assertEqual(job.top_k, expected)
                self.assertEqual(job.options["top_k"], expected)
                db.commit.assert_called_once()
                enqueue.assert_called_once_with(job.id)


if __name__ == "__main__":
    unittest.main()
