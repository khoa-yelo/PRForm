"""FASTA submission regressions using synthetic inputs and a mocked job queue."""
from __future__ import annotations

import gzip
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from Bio import SeqIO
from fastapi import HTTPException, UploadFile
from starlette.requests import Request

from prform_web import main
from prform_web.fasta import parse_fasta_text, validate_records, write_fasta
from prform_web.gff import extract_gff_sequence_ids, normalize_gff_sequence_ids, validate_gff_text
from prform_web.tasks import _renamed_record_notices


def synthetic_gff(accession: str) -> str:
    return (
        "##gff-version 3\n"
        f"##sequence-region {accession} 1 8\n"
        f"{accession}\tmock:source\tCDS\t1\t6\t.\t+\t0\t"
        "ID=cds:1;Parent=gene:1;product=synthetic protein\n"
    )


class FastaHeaderTests(unittest.TestCase):
    def test_normalized_ids_match_headers_read_by_the_predictor(self):
        for accession, expected in (
            ("synthetic;1", "synthetic_1"),
            ("synthetic.1:2-8", "synthetic.1_2-8"),
            ("synthetic:1;segment", "synthetic_1_segment"),
            ("synthetic_1.2-8", "synthetic_1.2-8"),
            ("hCoV-19/USA/CA-1/2020|EPI_ISL_402124|2020-01-01", "hCoV-19_USA_CA-1_2020_EPI_ISL_402124_2020-01-01"),
        ):
            with self.subTest(accession=accession), tempfile.TemporaryDirectory() as tmp:
                description = "  note: keep; punctuation"
                records = parse_fasta_text(f">{accession}{description}\nACGTACGT\n")
                validate_records(records, max_records=10, max_record_bases=100, max_total_bases=1000)
                self.assertEqual(records[0].accession_id, expected)
                self.assertEqual(records[0].original_id, accession)
                self.assertEqual(records[0].description, expected + description)
                path = Path(tmp) / "input.fasta"
                write_fasta(records, path)
                saved = SeqIO.read(path, "fasta")
                self.assertEqual(saved.id, expected)
                self.assertEqual(saved.description, expected + description)
                self.assertEqual(str(saved.seq), "ACGTACGT")
                self.assertEqual(parse_fasta_text(path.read_text(encoding="utf-8")), records)

    def test_every_link_unsafe_character_becomes_an_underscore(self):
        for accession in ("synthetic/1", "synthetic|1", "synthetic?1", "synthetic#1", "synthetic%1"):
            with self.subTest(accession=accession):
                records = parse_fasta_text(f">{accession}\nACGT\n")
                validate_records(records, max_records=10, max_record_bases=100, max_total_bases=1000)
                self.assertEqual(records[0].accession_id, "synthetic_1")

    def test_header_cleanup_and_empty_header_fallback_are_preserved(self):
        records = parse_fasta_text(">synthetic;1\tnote: keep; punctuation\nACGT\n>\nTGCA\n")
        self.assertEqual(records[0].description, "synthetic_1 note: keep; punctuation")
        self.assertEqual(records[1].accession_id, "record")


class GffSequenceIdTests(unittest.TestCase):
    def test_only_sequence_references_change_including_embedded_fasta(self):
        original = (
            synthetic_gff("synthetic:1;segment")
            + "# comment: keep; punctuation\n"
            + "##FASTA\n>synthetic:1;segment note: keep; punctuation\nACGTACGT\n"
        ).replace("\n", "\r\n")
        normalized = normalize_gff_sequence_ids(original)
        expected_id = "synthetic_1_segment"
        self.assertEqual(extract_gff_sequence_ids(normalized), {expected_id})
        validate_gff_text(normalized, accession_ids={expected_id})
        original_fields = original.splitlines()[2].split("\t")
        normalized_fields = normalized.splitlines()[2].split("\t")
        self.assertEqual(normalized_fields[0], expected_id)
        self.assertEqual(normalized_fields[1:], original_fields[1:])
        self.assertIn("# comment: keep; punctuation\r\n", normalized)
        self.assertIn(f">{expected_id} note: keep; punctuation\r\nACGTACGT\r\n", normalized)
        self.assertEqual(normalize_gff_sequence_ids(normalized), normalized)

    def test_safe_gff_is_unchanged(self):
        text = synthetic_gff("synthetic_1.2-8")
        self.assertEqual(normalize_gff_sequence_ids(text), text)

    def test_colliding_gff_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "both normalize to 'synthetic_1'"):
            normalize_gff_sequence_ids(synthetic_gff("synthetic:1") + synthetic_gff("synthetic;1"))

    def test_bundled_annotation_lookup_uses_normalized_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            examples = root / "examples"
            examples.mkdir()
            fasta_text = ">synthetic:1;segment\nACGTACGT\n"
            (examples / "synthetic.fasta").write_text(fasta_text, encoding="utf-8")
            (examples / "synthetic.gff").write_text(synthetic_gff("synthetic:1;segment"), encoding="utf-8")
            with patch.object(main, "files", return_value=root):
                bundled = main._find_bundled_annotation_for_records(parse_fasta_text(fasta_text))
            self.assertIsNotNone(bundled)
            filename, annotation = bundled
            self.assertEqual(filename, "synthetic.gff")
            self.assertEqual(extract_gff_sequence_ids(annotation), {"synthetic_1_segment"})


class FastaSubmissionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        self.db = MagicMock()
        self.db.query.return_value.filter.return_value.count.return_value = 0
        self.request = Request({"type": "http", "client": ("127.0.0.1", 12345)})
        self.settings = self.enterContext(patch.object(main, "settings"))
        self.settings.artifacts_root = self.root
        self.settings.max_upload_bytes = 10000
        self.settings.max_records = 10
        self.settings.max_record_bases = 1000
        self.settings.max_total_bases = 1000
        # Never inspect package examples or enqueue a real prediction.
        self.enterContext(patch.object(main, "_find_bundled_annotation_for_records", return_value=None))
        self.enqueue = self.enterContext(patch.object(main.process_job, "delay"))

    async def submit(self, **inputs):
        options = inputs.pop("options", {"run_prokka": False, "run_six_frame": False})
        response = await main.create_job(
            request=self.request, db=self.db, options=json.dumps(options), **inputs,
        )
        job = self.db.add.call_args.args[0]
        self.assertEqual(response.job_id, job.public_id)
        self.enqueue.assert_called_with(job.id)
        return job

    async def test_pasted_uploaded_and_gzipped_fasta_store_normalized_headers(self):
        text = ">synthetic;1 note: keep; punctuation\nACGTACGT\n>synthetic:2\nTGCATGCA\n"
        for mode in ("paste", "file", "gzip"):
            with self.subTest(mode=mode):
                if mode == "paste":
                    inputs = {"fasta_text": text}
                else:
                    content = text.encode()
                    filename = "synthetic.fasta"
                    if mode == "gzip":
                        content = gzip.compress(content)
                        filename += ".gz"
                    inputs = {"fasta_file": UploadFile(io.BytesIO(content), filename=filename)}
                job = await self.submit(**inputs)
                saved = Path(job.input_path).read_text(encoding="utf-8")
                self.assertEqual(saved, ">synthetic_1 note: keep; punctuation\nACGTACGT\n>synthetic_2\nTGCATGCA\n")

    async def test_uploaded_annotations_match_the_stored_fasta(self):
        for accession in ("synthetic;1", "synthetic:1"):
            with self.subTest(accession=accession):
                job = await self.submit(
                    fasta_text=f">{accession}\nACGTACGT\n",
                    annotation_file=UploadFile(io.BytesIO(synthetic_gff(accession).encode()), filename="synthetic.gff"),
                )
                saved_gff = (Path(job.output_dir) / "annotation.gff").read_text(encoding="utf-8")
                self.assertEqual(extract_gff_sequence_ids(saved_gff), {"synthetic_1"})
                self.assertIn("ID=cds:1;Parent=gene:1;product=synthetic protein", saved_gff)
                self.assertFalse(job.run_prokka)

    async def test_curated_gff_with_embedded_fasta_uses_the_same_ids(self):
        text = synthetic_gff("synthetic:1;segment") + "##FASTA\n>synthetic:1;segment\nACGTACGT\n"
        job = await self.submit(
            annotation_file=UploadFile(io.BytesIO(gzip.compress(text.encode())), filename="synthetic.gff.gz"),
            options={"submission_mode": "annotated", "run_six_frame": False},
        )
        self.assertEqual(Path(job.input_path).read_text(encoding="utf-8"), ">synthetic_1_segment\nACGTACGT\n")
        saved_gff = (Path(job.output_dir) / "annotation.gff").read_text(encoding="utf-8")
        self.assertIn("##FASTA\n>synthetic_1_segment\n", saved_gff)
        self.assertEqual(extract_gff_sequence_ids(saved_gff), {"synthetic_1_segment"})

    async def test_normalization_collisions_are_rejected_before_storage_or_queueing(self):
        for second_id in ("synthetic_1", "synthetic:1", "synthetic|1"):
            with self.subTest(second_id=second_id), self.assertRaises(HTTPException) as raised:
                await self.submit(fasta_text=f">synthetic;1\nACGT\n>{second_id}\nTGCA\n")
            self.assertEqual(raised.exception.status_code, 400)
            self.assertIn(f"Record names 'synthetic;1' and '{second_id}' both become 'synthetic_1'", raised.exception.detail)
        self.db.add.assert_not_called()
        self.enqueue.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    async def test_renamed_records_are_listed_for_the_results_page(self):
        job = await self.submit(fasta_text=">A/duck/1|EPI_1 strain\nACGTACGT\n>safe.1\nTGCATGCA\n")
        renamed = json.loads((Path(job.output_dir) / "renamed_records.json").read_text(encoding="utf-8"))
        self.assertEqual(renamed, [{"original": "A/duck/1|EPI_1", "renamed": "A_duck_1_EPI_1"}])
        notices = _renamed_record_notices(Path(job.output_dir))
        self.assertEqual([notice["code"] for notice in notices], ["records_renamed"])
        self.assertIn("A/duck/1|EPI_1 → A_duck_1_EPI_1", notices[0]["message"])

    async def test_safe_names_produce_no_rename_notice(self):
        job = await self.submit(fasta_text=">safe.1\nACGTACGT\n")
        self.assertFalse((Path(job.output_dir) / "renamed_records.json").exists())
        self.assertEqual(_renamed_record_notices(Path(job.output_dir)), [])

    async def test_colliding_gff_ids_return_a_submission_error(self):
        text = synthetic_gff("synthetic:1") + synthetic_gff("synthetic;1")
        with self.assertRaises(HTTPException) as raised:
            await self.submit(
                fasta_text=">synthetic:1\nACGTACGT\n",
                annotation_file=UploadFile(io.BytesIO(text.encode()), filename="synthetic.gff"),
            )
        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("both normalize to 'synthetic_1'", raised.exception.detail)
        self.db.add.assert_not_called()
        self.enqueue.assert_not_called()


if __name__ == "__main__":
    unittest.main()
