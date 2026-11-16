from __future__ import annotations

import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prform_web.examples import load_web_example, load_web_example_annotation
from prform_web.main import get_web_example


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

    def test_example_annotations_load_from_configured_directory(self) -> None:
        # Synthetic fixtures only: never open the downloaded annotation archives.
        annotations = {
            "influenza-genome": "GCF_000865725.1_ViralMultiSegProj15521_genomic.gff.gz",
            "sars-cov2": "GCF_009858895.2_ASM985889v3_genomic.gff.gz",
            "nanovirus-no-prf": "GCF_000914275.1_ViralMultiSegProj233603_genomic.gff.gz",
        }
        fixture = "##gff-version 3\nexample_one\tmock\tCDS\t1\t3\t.\t+\t0\tID=cds\n"
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            with patch.dict("os.environ", {"WEB_TEST_DIR": str(directory)}):
                for example_id, filename in annotations.items():
                    with self.subTest(example_id=example_id):
                        self.assertIsNone(load_web_example_annotation(example_id))
                        (directory / filename).write_bytes(gzip.compress(fixture.encode()))
                        self.assertEqual(
                            load_web_example_annotation(example_id),
                            (filename.removesuffix(".gz"), fixture),
                        )

    def test_corrupt_and_unknown_annotations_are_unavailable(self) -> None:
        with patch.object(Path, "read_bytes", return_value=b"not a gzip archive"):
            self.assertIsNone(load_web_example_annotation("sars-cov2"))
        with patch.object(Path, "read_bytes") as read:
            self.assertIsNone(load_web_example_annotation("not-an-example"))
            read.assert_not_called()

    def test_api_example_returns_its_annotation_only_when_supplied(self) -> None:
        fasta = ">example_one\nACGT\n"
        annotation = "##gff-version 3\nexample_one\tmock\tCDS\t1\t3\t.\t+\t0\tID=cds\n"
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "GCF_009858895.2_ASM985889v3_genomic.fna.gz").write_bytes(gzip.compress(fasta.encode()))
            with patch.dict("os.environ", {"WEB_TEST_DIR": str(directory)}):
                without_annotation = get_web_example("sars-cov2")
                self.assertEqual(without_annotation["fasta_text"], fasta)
                self.assertIsNone(without_annotation["annotation_filename"])
                self.assertIsNone(without_annotation["annotation_text"])

                (directory / "GCF_009858895.2_ASM985889v3_genomic.gff.gz").write_bytes(
                    gzip.compress(annotation.encode())
                )
                with_annotation = get_web_example("sars-cov2")
                self.assertEqual(with_annotation["fasta_text"], fasta)
                self.assertEqual(with_annotation["annotation_filename"], "GCF_009858895.2_ASM985889v3_genomic.gff")
                self.assertEqual(with_annotation["annotation_text"], annotation)


if __name__ == "__main__":
    unittest.main()
