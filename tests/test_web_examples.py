from __future__ import annotations

import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prform_web.examples import load_web_example


class WebExampleTests(unittest.TestCase):
    def test_archive_examples_load_from_configured_directory(self) -> None:
        # Synthetic fixtures only: never open the downloaded genome archives.
        examples = {
            "influenza-genome": (
                "GCF_000865725.1_ViralMultiSegProj15521_genomic.fna.gz",
                "Influenza A — full genome",
            ),
            "sars-cov2": (
                "GCF_009858895.2_ASM985889v3_genomic.fna.gz",
                "SARS-CoV-2",
            ),
        }
        fixture = ">example_one\nACGT\n>example_two\nTGCA\n"
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            with patch.dict("os.environ", {"WEB_TEST_DIR": str(directory)}):
                for example_id, (filename, label) in examples.items():
                    with self.subTest(example_id=example_id):
                        (directory / filename).write_bytes(gzip.compress(fixture.encode()))
                        metadata, text = load_web_example(example_id)
                        self.assertEqual(metadata["label"], label)
                        self.assertEqual(text, fixture)

    def test_default_directory_is_workspace_web_test(self) -> None:
        expected_directory = Path(__file__).resolve().parents[2] / "web_test"
        with patch.dict("os.environ", {}, clear=True):
            with patch.object(Path, "read_bytes", autospec=True, return_value=gzip.compress(b">example\nACGT\n")) as read:
                self.assertIsNotNone(load_web_example("sars-cov2"))
        self.assertEqual(read.call_args.args[0], expected_directory / "GCF_009858895.2_ASM985889v3_genomic.fna.gz")

    def test_unknown_and_retired_ids_do_not_read_files(self) -> None:
        with patch.object(Path, "read_bytes") as read:
            for example_id in ("not-an-example", "../web_test", "influenza-plus1", "khosta-minus1"):
                self.assertIsNone(load_web_example(example_id))
            read.assert_not_called()

    def test_missing_and_corrupt_archives_are_unavailable(self) -> None:
        with patch.object(Path, "read_bytes", side_effect=FileNotFoundError):
            self.assertIsNone(load_web_example("influenza-genome"))
        with patch.object(Path, "read_bytes", return_value=b"not a gzip archive"):
            self.assertIsNone(load_web_example("sars-cov2"))


if __name__ == "__main__":
    unittest.main()
