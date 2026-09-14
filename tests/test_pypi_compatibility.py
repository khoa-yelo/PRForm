from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import h5py
import numpy as np

from prform_web.annotations import apply_annotated_prf_sites, annotated_prf_sites_from_gff, seed_prf_products
from prform_web.fasta import FastaRecord, parse_fasta_text
from prform_web.main import _find_bundled_annotation_for_records, _load_web_example
from prform_web.prediction import (
    _write_csv,
    _write_profiles_h5,
    build_results,
    normalize_prform_records,
    read_track_bytes,
    run_prform,
)
from prform_web.schemas import JobOptions


def _published_single_strand_record(accession_id: str = "single") -> dict:
    return {
        "accession_id": accession_id,
        "length": 4,
        "strand": "+",
        "no_PRF_prob": np.array([0.93, 0.70, 0.70, 0.65], dtype=np.float32),
        "minus1_PRF_prob": np.array([0.04, 0.20, 0.05, 0.15], dtype=np.float32),
        "plus1_PRF_prob": np.array([0.03, 0.10, 0.25, 0.20], dtype=np.float32),
        "top": [
            {"pos": 3, "minus1_PRF_prob": 0.05, "plus1_PRF_prob": 0.25, "type": 1},
            {"pos": 2, "minus1_PRF_prob": 0.20, "plus1_PRF_prob": 0.10, "type": 0},
        ],
        "fwd": None,
        "rev": None,
    }


def _published_both_strands_record() -> dict:
    """Return an asymmetric reverse winner already in input-genome coordinates."""
    fwd = {
        "no_PRF_prob": np.array([0.80, 0.10, 0.70, 0.75, 0.90], dtype=np.float32),
        "minus1_PRF_prob": np.array([0.10, 0.05, 0.20, 0.15, 0.05], dtype=np.float32),
        "plus1_PRF_prob": np.array([0.10, 0.85, 0.10, 0.10, 0.05], dtype=np.float32),
        "top": [
            {"pos": 2, "minus1_PRF_prob": 0.05, "plus1_PRF_prob": 0.85, "type": 1},
        ],
    }
    rev = {
        "no_PRF_prob": np.array([0.90, 0.80, 0.70, 0.10, 0.60], dtype=np.float32),
        "minus1_PRF_prob": np.array([0.02, 0.03, 0.04, 0.85, 0.05], dtype=np.float32),
        "plus1_PRF_prob": np.array([0.08, 0.17, 0.26, 0.05, 0.35], dtype=np.float32),
        "top": [
            {"pos": 4, "minus1_PRF_prob": 0.85, "plus1_PRF_prob": 0.05, "type": -1},
        ],
    }
    return {
        "accession_id": "reverse_winner",
        "length": 5,
        "strand": "-",
        **rev,
        "fwd": fwd,
        "rev": rev,
    }


class PublishedPackageCompatibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        # Resource loading is exercised only against temporary synthetic files.
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        root = Path(temporary_directory.name)
        example_dir = root / "examples" / "no_PRF"
        example_dir.mkdir(parents=True)
        self.synthetic_fasta = ">synthetic_example\nACGTACGTACGT\n"
        (example_dir / "nanovirus.fasta").write_text(self.synthetic_fasta, encoding="utf-8")
        (example_dir / "synthetic.gff").write_text(
            "##gff-version 3\n"
            "synthetic_example\tmock\tCDS\t1\t6\t.\t+\t0\tID=one;product=synthetic protein one\n"
            "synthetic_example\tmock\tCDS\t7\t12\t.\t+\t0\tID=two;product=synthetic protein two\n",
            encoding="utf-8",
        )
        for target in ("prform_web.examples.files", "prform_web.main.files"):
            resource_patch = patch(target, return_value=root)
            resource_patch.start()
            self.addCleanup(resource_patch.stop)

    def test_public_web_examples_load_the_packaged_fastas(self) -> None:
        expected_examples = {
            "nanovirus-no-prf": "synthetic_example",
        }

        for example_id, accession_prefix in expected_examples.items():
            with self.subTest(example_id=example_id):
                bundled_example = _load_web_example(example_id)
                self.assertIsNotNone(bundled_example)
                metadata, fasta_text = bundled_example
                self.assertTrue(metadata["label"])
                self.assertTrue(metadata["expected"])
                self.assertIn(f">{accession_prefix}", fasta_text)

        self.assertIsNone(_load_web_example("not-an-example"))

    def test_exact_bundled_fasta_match_gets_curated_named_annotation(self) -> None:
        bundled_annotation = _find_bundled_annotation_for_records(parse_fasta_text(self.synthetic_fasta))

        self.assertIsNotNone(bundled_annotation)
        annotation_name, annotation_text = bundled_annotation
        self.assertEqual(annotation_name, "synthetic.gff")
        self.assertIn("product=synthetic protein one", annotation_text)
        self.assertIn("product=synthetic protein two", annotation_text)
        self.assertNotIn("product=unannotated protein", annotation_text)

    def test_bundled_annotation_rejects_reused_accession_with_altered_sequence(self) -> None:
        bundled_record = parse_fasta_text(self.synthetic_fasta)[0]
        replacement = "A" if bundled_record.sequence[0].upper() != "A" else "C"
        altered_record = FastaRecord(
            accession_id=bundled_record.accession_id,
            description=bundled_record.description,
            sequence=replacement + bundled_record.sequence[1:],
        )

        self.assertIsNone(_find_bundled_annotation_for_records([altered_record]))

    def test_job_options_defaults_to_one_strand_and_accepts_both_strands(self) -> None:
        self.assertFalse(JobOptions().both_strands)
        self.assertFalse(JobOptions.model_validate_json("{}").both_strands)
        self.assertTrue(JobOptions.model_validate({"both_strands": True}).both_strands)

    def test_run_prform_forwards_default_and_enabled_both_strands_to_predictor(self) -> None:
        predictor = MagicMock()
        predictor.predict_fasta.side_effect = lambda *args, **kwargs: [
            _published_single_strand_record(kwargs.get("accession_id", "single"))
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            fasta_path = root / "input.fasta"
            fasta_path.write_text(">single\nATGC\n", encoding="utf-8")

            with patch("prform_web.prediction.get_predictor", return_value=predictor):
                run_prform(fasta_path, root / "forward", top_k=2)
                run_prform(fasta_path, root / "both", top_k=2, both_strands=True)

            self.assertTrue((root / "forward" / "predictions.csv").exists())
            self.assertTrue((root / "both" / "predictions.h5").exists())

        self.assertEqual(
            predictor.predict_fasta.call_args_list,
            [
                call(str(fasta_path), top_k=2, both_strands=False),
                call(str(fasta_path), top_k=2, both_strands=True),
            ],
        )

    def test_v021_record_keeps_a_visible_type_zero_peak_and_three_tracks(self) -> None:
        published_record = _published_single_strand_record("no_prf")

        records = normalize_prform_records([published_record], top_k=3)
        record = records[0]

        self.assertEqual(record["length"], 4)
        self.assertEqual(record["strand"], "+")
        self.assertIsNone(record["fwd"])
        self.assertIsNone(record["rev"])
        self.assertAlmostEqual(record["sequence_prob"], 0.35, places=6)
        self.assertEqual([peak["pos"] for peak in record["top"]], [3, 2, -1])
        self.assertEqual(record["top"][1]["type"], 0)
        self.assertTrue(np.isnan(record["top"][0]["flank_minus1"]))

        payload = build_results(records, "job-1")
        self.assertEqual(payload[0]["top_peaks"][1]["type"], 0)
        self.assertIsNone(payload[0]["top_peaks"][0]["flank_minus1"])
        first_peak = payload[0]["top_peaks"][0]
        self.assertAlmostEqual(first_peak["no_PRF_prob"], 0.70)
        self.assertAlmostEqual(first_peak["minus1_PRF_prob"], 0.05)
        self.assertAlmostEqual(first_peak["plus1_PRF_prob"], 0.25)
        self.assertAlmostEqual(first_peak["prob"], 0.30)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            _write_csv(records, output_dir / "predictions.csv", top_k=3)
            _write_profiles_h5(records, output_dir / "predictions.h5", top_k=3)

            with h5py.File(output_dir / "predictions.h5", "r") as handle:
                tracks = handle["per_nucleotide/no_prf"]
                self.assertEqual(
                    set(tracks.keys()),
                    {"no_PRF_prob", "minus1_PRF_prob", "plus1_PRF_prob"},
                )

            body, length = read_track_bytes(output_dir / "predictions.h5", "no_prf")
            self.assertEqual(length, 4)
            self.assertEqual(len(body), 3 * length * np.dtype("<f4").itemsize)

    def test_legacy_record_without_strand_defaults_to_forward(self) -> None:
        legacy_record = {
            "accession_id": "legacy",
            "length": 2,
            "sequence_prob": 0.2,
            "cal_probs_3": np.array(
                [[0.8, 0.7], [0.1, 0.2], [0.1, 0.1]],
                dtype=np.float32,
            ),
            "flank_minus1": np.array([0.1, 0.2], dtype=np.float32),
            "flank_plus1": np.array([0.1, 0.1], dtype=np.float32),
            "top": [
                {
                    "pos": 2,
                    "prob": 0.3,
                    "type": 0,
                    "flank_minus1": 0.2,
                    "flank_plus1": 0.1,
                }
            ],
        }

        record = normalize_prform_records([legacy_record], top_k=1)[0]

        self.assertEqual(record["strand"], "+")
        self.assertIsNone(record["fwd"])
        self.assertIsNone(record["rev"])
        self.assertNotIn("strand", legacy_record)

        payload_peak = build_results([record], "legacy-job")[0]["top_peaks"][0]
        self.assertAlmostEqual(payload_peak["no_PRF_prob"], 0.7)
        self.assertAlmostEqual(payload_peak["minus1_PRF_prob"], 0.2)
        self.assertAlmostEqual(payload_peak["plus1_PRF_prob"], 0.1)

    def test_reverse_winner_preserves_published_coordinates_and_class_channels(self) -> None:
        published_record = _published_both_strands_record()

        record = normalize_prform_records([published_record], top_k=2)[0]

        self.assertEqual(record["strand"], "-")
        self.assertEqual(record["top"][0]["pos"], 4)
        self.assertEqual(record["top"][0]["type"], -1)
        self.assertAlmostEqual(record["top"][0]["minus1_PRF_prob"], 0.85)
        self.assertAlmostEqual(record["top"][0]["plus1_PRF_prob"], 0.05)
        np.testing.assert_array_equal(
            record["cal_probs_3"][1],
            published_record["minus1_PRF_prob"],
        )
        np.testing.assert_array_equal(
            record["cal_probs_3"][2],
            published_record["plus1_PRF_prob"],
        )

        self.assertIsNotNone(record["fwd"])
        self.assertIsNotNone(record["rev"])
        self.assertEqual(record["fwd"]["top"][0]["pos"], 2)
        self.assertEqual(record["rev"]["top"][0]["pos"], 4)
        np.testing.assert_array_equal(
            record["rev"]["cal_probs_3"][1],
            published_record["rev"]["minus1_PRF_prob"],
        )
        np.testing.assert_array_equal(
            record["rev"]["cal_probs_3"][2],
            published_record["rev"]["plus1_PRF_prob"],
        )
        self.assertAlmostEqual(record["cal_probs_3"][1, 3], record["top"][0]["minus1_PRF_prob"])
        self.assertAlmostEqual(record["cal_probs_3"][2, 3], record["top"][0]["plus1_PRF_prob"])

        payload = build_results([record], "job-reverse")
        self.assertEqual(payload[0]["strand"], "-")
        self.assertEqual(payload[0]["top_peaks"][0]["pos"], 4)
        self.assertAlmostEqual(payload[0]["top_peaks"][0]["no_PRF_prob"], 0.10)
        self.assertAlmostEqual(payload[0]["top_peaks"][0]["minus1_PRF_prob"], 0.85)
        self.assertAlmostEqual(payload[0]["top_peaks"][0]["plus1_PRF_prob"], 0.05)

    def test_both_strands_csv_and_h5_keep_flat_winner_and_orientation_views(self) -> None:
        published_record = _published_both_strands_record()
        records = normalize_prform_records([published_record], top_k=2)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            csv_path = output_dir / "predictions.csv"
            h5_path = output_dir / "predictions.h5"
            _write_csv(records, csv_path, top_k=2)
            _write_profiles_h5(records, h5_path, top_k=2)

            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["strand"], "-")
            self.assertEqual(row["top1_pos"], "4")
            self.assertEqual(row["fwd_top1_pos"], "2")
            self.assertEqual(row["rev_top1_pos"], "4")
            self.assertAlmostEqual(float(row["fwd_top1_plus1_PRF_prob"]), 0.85)
            self.assertAlmostEqual(float(row["rev_top1_minus1_PRF_prob"]), 0.85)
            self.assertAlmostEqual(float(row["rev_top1_plus1_PRF_prob"]), 0.05)

            with h5py.File(h5_path, "r") as handle:
                record_summary = handle["records"]
                self.assertEqual(record_summary["strand"].asstr()[0], "-")
                self.assertEqual(int(record_summary["top1_pos"][0]), 4)
                self.assertEqual(int(record_summary["fwd_top1_pos"][0]), 2)
                self.assertEqual(int(record_summary["rev_top1_pos"][0]), 4)
                self.assertAlmostEqual(float(record_summary["rev_top1_minus1_PRF_prob"][0]), 0.85)
                self.assertAlmostEqual(float(record_summary["rev_top1_plus1_PRF_prob"][0]), 0.05)

                tracks = handle["per_nucleotide/reverse_winner"]
                self.assertEqual(
                    set(tracks.keys()),
                    {"no_PRF_prob", "minus1_PRF_prob", "plus1_PRF_prob", "fwd", "rev"},
                )
                self.assertEqual(
                    set(tracks["fwd"].keys()),
                    {"no_PRF_prob", "minus1_PRF_prob", "plus1_PRF_prob"},
                )
                self.assertEqual(
                    set(tracks["rev"].keys()),
                    {"no_PRF_prob", "minus1_PRF_prob", "plus1_PRF_prob"},
                )
                np.testing.assert_array_equal(
                    tracks["minus1_PRF_prob"][:],
                    published_record["minus1_PRF_prob"],
                )
                np.testing.assert_array_equal(
                    tracks["plus1_PRF_prob"][:],
                    published_record["plus1_PRF_prob"],
                )
                np.testing.assert_array_equal(
                    tracks["rev/minus1_PRF_prob"][:],
                    published_record["rev"]["minus1_PRF_prob"],
                )
                np.testing.assert_array_equal(
                    tracks["fwd/plus1_PRF_prob"][:],
                    published_record["fwd"]["plus1_PRF_prob"],
                )

            body, length = read_track_bytes(h5_path, "reverse_winner")
            self.assertEqual(length, 5)
            winner_tracks = np.frombuffer(body, dtype="<f4").reshape(3, length)
            np.testing.assert_array_equal(winner_tracks[1], published_record["minus1_PRF_prob"])
            np.testing.assert_array_equal(winner_tracks[2], published_record["plus1_PRF_prob"])

    def test_minus_strand_split_cds_gff_parsing_and_override_set_strand(self) -> None:
        gff_text = "\n".join(
            [
                "##gff-version 3",
                (
                    "virus\tRefSeq\tCDS\t100\t201\t.\t-\t0\t"
                    "ID=poly;protein_id=poly;exception=ribosomal%20slippage;product=polyprotein"
                ),
                (
                    "virus\tRefSeq\tCDS\t200\t299\t.\t-\t0\t"
                    "ID=poly;protein_id=poly;exception=ribosomal%20slippage;product=polyprotein"
                ),
                "",
            ]
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            gff_path = Path(temporary_directory) / "minus.gff"
            gff_path.write_text(gff_text, encoding="utf-8")

            sites_by_record = annotated_prf_sites_from_gff(gff_path)
            self.assertEqual(set(sites_by_record), {"virus"})
            self.assertEqual(len(sites_by_record["virus"]), 1)
            site = sites_by_record["virus"][0]
            self.assertEqual(site["pos"], 200)
            self.assertEqual(site["type"], -1)
            self.assertEqual(site["strand"], "-")

            forward_tracks = np.tile(
                np.array([[0.8], [0.1], [0.1]], dtype=np.float32),
                (1, 300),
            )
            reverse_tracks = np.tile(
                np.array([[0.1], [0.85], [0.05]], dtype=np.float32),
                (1, 300),
            )
            records = [
                {
                    "accession_id": "virus",
                    "length": 300,
                    "strand": "+",
                    "sequence_prob": 0.1,
                    "cal_probs_3": forward_tracks,
                    "fwd": {"cal_probs_3": forward_tracks},
                    "rev": {"cal_probs_3": reverse_tracks},
                    "top": [],
                }
            ]
            changed = apply_annotated_prf_sites(records, gff_path, top_k=2)

        self.assertTrue(changed)
        self.assertEqual(records[0]["strand"], "-")
        self.assertEqual(records[0]["sequence_prob"], 1.0)
        self.assertEqual(records[0]["top"][0]["pos"], 200)
        self.assertEqual(records[0]["top"][0]["type"], -1)
        self.assertEqual(records[0]["top"][0]["source"], "gff_ribosomal_slippage")
        self.assertEqual(records[0]["top"][1]["pos"], -1)
        np.testing.assert_array_equal(records[0]["cal_probs_3"], reverse_tracks)

        payload_peak = build_results(records, "annotated-minus")[0]["top_peaks"][0]
        self.assertEqual(payload_peak["source"], "gff_ribosomal_slippage")
        self.assertEqual(payload_peak["prob"], 1.0)
        self.assertAlmostEqual(payload_peak["no_PRF_prob"], 0.1)
        self.assertAlmostEqual(payload_peak["minus1_PRF_prob"], 0.85)
        self.assertAlmostEqual(payload_peak["plus1_PRF_prob"], 0.05)

    def test_seed_products_filters_annotations_to_the_winning_strand(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            fasta_path = root / "input.fasta"
            gff_path = root / "annotation.gff"
            output_dir = root / "output"
            fasta_path.write_text(">virus\nATGATGATGTAA\n", encoding="utf-8")
            gff_path.write_text("##gff-version 3\n", encoding="utf-8")
            completed = MagicMock(returncode=0)

            with patch("prform_web.annotations.subprocess.run", return_value=completed) as run:
                manifest = seed_prf_products(
                    fasta_path,
                    gff_path,
                    output_dir,
                    {"virus": [{"pos": 4, "type": -1}]},
                    {"virus": "-"},
                )

            self.assertIsNotNone(manifest)
            self.assertTrue(manifest.exists())
            command = run.call_args.args[0]
            strand_index = command.index("--strand")
            self.assertEqual(command[strand_index + 1], "-")


if __name__ == "__main__":
    unittest.main()
