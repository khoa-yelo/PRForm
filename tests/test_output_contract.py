"""Output-contract checks using only constructed records and temporary artifacts.

No predictor or external annotation executable is instantiated. Installed CLI
serialization helpers are loaded from their source AST, excluding all inference
code, imports, examples, and package data.
"""
from __future__ import annotations

import ast
import csv
import json
import tempfile
import unittest
from importlib.metadata import distribution
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
from fastapi import HTTPException

from prform_web import main
from prform_web.models import JobState
from prform_web.prediction import (
    _safe_float,
    _write_csv,
    _write_profiles_h5,
    build_results,
    normalize_prform_records,
    read_track_bytes,
)


def synthetic_raw(accession="synthetic_a"):
    return {
        "accession_id": accession, "length": 2, "strand": "+",
        "no_PRF_prob": np.array([0.7, 0.1], dtype=np.float32),
        "minus1_PRF_prob": np.array([0.2, 0.6], dtype=np.float32),
        "plus1_PRF_prob": np.array([0.1, 0.3], dtype=np.float32),
        "top": [
            {"pos": 2, "minus1_PRF_prob": 0.6, "plus1_PRF_prob": 0.3, "type": -1},
            {"pos": 1, "minus1_PRF_prob": 0.2, "plus1_PRF_prob": 0.1, "type": 0},
            {"pos": -1, "minus1_PRF_prob": np.nan, "plus1_PRF_prob": np.nan, "type": 0},
        ],
        "fwd": None, "rev": None,
    }


def installed_serializers():
    package = distribution("prform")
    if package.version != "0.2.1":
        raise AssertionError(f"Audit expects installed prform 0.2.1, found {package.version}")
    source = Path(package.locate_file("prform/cli.py")).read_text(encoding="utf-8")
    names = {
        "_TOP_SCALAR_DTYPES", "_MISSING_PEAK", "_TRACK_NAMES",
        "_strand_prefixes", "_top_fields", "_csv_fields", "_peaks_for",
        "_csv_row", "_write_tracks", "_write_record_per_nucleotide", "_write_records_group",
    }
    nodes = []
    found = set()
    for node in ast.parse(source).body:
        node_names = {node.name} if isinstance(node, ast.FunctionDef) else (
            {target.id for target in node.targets if isinstance(target, ast.Name)}
            if isinstance(node, ast.Assign) else set()
        )
        if node_names & names:
            nodes.append(node)
            found.update(node_names & names)
    if found != names:
        raise AssertionError(f"Installed serialization contract changed: {names - found}")
    namespace = {"np": np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "installed-prform-serializer", "exec"), namespace)
    return namespace


class OutputContractTests(unittest.TestCase):
    def test_installed_cli_and_web_exports_have_documented_differences(self):
        cli = installed_serializers()
        for both in (False, True):
            with self.subTest(both=both), tempfile.TemporaryDirectory() as tmp:
                raw = synthetic_raw()
                if both:
                    raw["fwd"] = {key: raw[key] for key in ("no_PRF_prob", "minus1_PRF_prob", "plus1_PRF_prob", "top")}
                    raw["rev"] = {
                        "no_PRF_prob": raw["no_PRF_prob"].copy(),
                        "minus1_PRF_prob": raw["plus1_PRF_prob"].copy(),
                        "plus1_PRF_prob": raw["minus1_PRF_prob"].copy(),
                        "top": [
                            {**peak, "minus1_PRF_prob": peak["plus1_PRF_prob"],
                             "plus1_PRF_prob": peak["minus1_PRF_prob"], "type": 1 if peak["type"] == -1 else 0}
                            for peak in raw["top"]
                        ],
                    }
                fields = cli["_csv_fields"](3, both)
                package_row = cli["_csv_row"](raw, 3, both)
                adapted = normalize_prform_records([raw], top_k=3)
                root = Path(tmp)
                _write_csv(adapted, root / "web.csv", 3)
                _write_profiles_h5(adapted, root / "web.h5", 3)
                with (root / "web.csv").open(newline="", encoding="utf-8") as handle:
                    web_row = next(csv.DictReader(handle))
                additions = {"strand"}
                if both:
                    additions |= {f"top{k}_{key}" for k in (1, 2, 3)
                                  for key in ("pos", "type", "minus1_PRF_prob", "plus1_PRF_prob")}
                self.assertEqual(set(web_row), set(fields) | additions)
                for key in fields:
                    if key == "accession_id":
                        self.assertEqual(web_row[key], package_row[key])
                    elif np.isnan(float(package_row[key])):
                        self.assertTrue(np.isnan(float(web_row[key])))
                    else:
                        self.assertAlmostEqual(float(web_row[key]), float(package_row[key]), places=6)
                summary = {key: [package_row[key]] for key in fields}
                with h5py.File(root / "cli.h5", "w") as handle:
                    cli["_write_records_group"](handle, summary, 3, both)
                    cli["_write_record_per_nucleotide"](handle.create_group("per_nucleotide"), raw, both)
                with h5py.File(root / "cli.h5") as package_h5, h5py.File(root / "web.h5") as web_h5:
                    self.assertEqual(set(package_h5["records"]), set(fields))
                    self.assertEqual(set(web_h5["records"]), set(fields) | additions)
                    for orientation in ("fwd/", "rev/") if both else ("",):
                        for channel in ("no_PRF_prob", "minus1_PRF_prob", "plus1_PRF_prob"):
                            path = f"per_nucleotide/synthetic_a/{orientation}{channel}"
                            np.testing.assert_array_equal(package_h5[path][:], web_h5[path][:])

    def test_records_order_coordinates_padding_and_zero_are_preserved(self):
        first, second = synthetic_raw(), synthetic_raw("synthetic_b")
        second["strand"] = "-"
        second["no_PRF_prob"][1] = 0.0
        records = normalize_prform_records([first, second], top_k=3)
        payload = build_results(records, "synthetic-job")
        self.assertEqual([record["accession_id"] for record in payload], ["synthetic_a", "synthetic_b"])
        self.assertEqual([record["strand"] for record in payload], ["+", "-"])
        for record in payload:
            self.assertEqual([peak["pos"] for peak in record["top_peaks"]], [2, 1])
            self.assertEqual([peak["rank"] for peak in record["top_peaks"]], [1, 2])
            self.assertEqual([peak["type"] for peak in record["top_peaks"]], [-1, 0])
            self.assertEqual(record["sequence_prob_kind"], "max_per_position_prf")
        self.assertEqual(payload[1]["top_peaks"][0]["no_PRF_prob"], 0.0)
        self.assertEqual(normalize_prform_records(records, top_k=3)[0]["sequence_prob_kind"], "max_per_position_prf")

    def test_missing_and_nonfinite_values_are_null_not_zero(self):
        raw = synthetic_raw()
        raw["minus1_PRF_prob"][1] = np.nan
        raw["top"][0]["minus1_PRF_prob"] = None
        peak = build_results(normalize_prform_records([raw], top_k=3), "synthetic-job")[0]["top_peaks"][0]
        self.assertIsNone(peak["minus1_PRF_prob"])
        self.assertIsNone(peak["prob"])
        self.assertAlmostEqual(peak["plus1_PRF_prob"], 0.3)
        json.dumps(peak, allow_nan=False)
        for value in (None, np.nan, np.inf, -np.inf):
            self.assertIsNone(_safe_float(value))
        self.assertEqual(_safe_float(0), 0.0)

    def test_missing_candidate_class_is_not_silently_no_prf(self):
        for value in (None, 2, 0.5, True):
            raw = synthetic_raw()
            raw["top"][0]["type"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "valid class"):
                normalize_prform_records([raw], top_k=3)

    def test_annotation_sentinels_do_not_become_modern_probabilities(self):
        for alternate_tracks_available in (False, True):
            with self.subTest(alternate_tracks_available=alternate_tracks_available):
                record = normalize_prform_records([synthetic_raw()], top_k=3)[0]
                record["strand"] = "-"
                record["sequence_prob"] = 1.0
                record["top"] = [{"pos": 1, "type": -1, "prob": 1.0, "flank_minus1": 1.0,
                                  "flank_plus1": 0.0, "source": "gff_ribosomal_slippage"}]
                if alternate_tracks_available:
                    displayed = np.array([[0.6, 0.5], [0.3, 0.2], [0.1, 0.3]], dtype=np.float32)
                    record["rev"] = {"cal_probs_3": displayed}
                    record["cal_probs_3"] = displayed
                payload = build_results([record], "synthetic-annotated")[0]
                self.assertEqual(payload["probability_strand"], "-" if alternate_tracks_available else "+")
                self.assertAlmostEqual(payload["sequence_prob"], 0.5 if alternate_tracks_available else 0.9, places=6)
                self.assertEqual(payload["top_peaks"][0]["source"], "gff_ribosomal_slippage")
                self.assertEqual(payload["top_peaks"][0]["type"], -1)
                self.assertAlmostEqual(payload["top_peaks"][0]["prob"], 0.4 if alternate_tracks_available else 0.3, places=6)
                self.assertIsNone(payload["top_peaks"][0]["flank_minus1"])
                self.assertIsNone(payload["top_peaks"][0]["flank_plus1"])
                self.assertEqual(record["sequence_prob"], 1.0)
                self.assertEqual(record["top"][0]["prob"], 1.0)

    def test_legacy_score_retains_its_own_meaning(self):
        legacy = normalize_prform_records([synthetic_raw()], top_k=3)[0]
        legacy.pop("sequence_prob_kind")
        legacy.pop("probability_strand")
        legacy["sequence_prob"] = 0.42
        record = normalize_prform_records([legacy], top_k=3)[0]
        payload = build_results([record], "synthetic-legacy")[0]
        self.assertEqual(payload["sequence_prob_kind"], "legacy_sequence_probability")
        self.assertEqual(payload["sequence_prob"], 0.42)
        self.assertIsNone(payload["probability_strand"])

    def test_unmarked_saved_json_is_not_retagged_with_current_meaning(self):
        record = {"accession_id": "synthetic_legacy", "length": 2, "sequence_prob": 0.42, "top_peaks": []}
        payload = {"job_id": "synthetic-legacy", "options": {}, "records": [record], "downloads": {}}
        job = SimpleNamespace(state=JobState.done, output_dir="synthetic-unused-path")
        with patch.object(main, "get_live_job_or_410", return_value=job), \
             patch.object(Path, "read_text", return_value=json.dumps(payload)) as read:
            response = main.get_job_results("synthetic-legacy", db=object())
        self.assertEqual(response.records[0], record)
        self.assertNotIn("sequence_prob_kind", response.records[0])
        read.assert_called_once_with(encoding="utf-8")

    def test_sequence_annotation_and_six_frame_endpoints_are_independent(self):
        job = SimpleNamespace(input_path="synthetic-unused-input", output_dir="synthetic-unused-output")
        record = SimpleNamespace(accession_id="synthetic_a", sequence="NN", length=2)
        with patch.object(main, "get_live_job_or_410", return_value=job), \
             patch.object(Path, "read_text", return_value="mock input"), \
             patch.object(main, "parse_fasta_text", return_value=[record]), \
             patch.object(main, "_annotation_artifact_path", return_value=None), \
             patch.object(Path, "exists", return_value=False):
            sequence = main.get_record_sequence("synthetic-job", "synthetic_a", db=object())
            self.assertEqual(sequence["accession_id"], "synthetic_a")
            for endpoint in (main.get_annotation_gff, main.get_six_frame):
                with self.assertRaises(HTTPException) as raised:
                    endpoint("synthetic-job", "synthetic_a", db=object())
                self.assertEqual(raised.exception.status_code, 404)

    def test_binary_transport_is_three_channels_in_record_order(self):
        records = normalize_prform_records([synthetic_raw(), synthetic_raw("synthetic_b")], top_k=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.h5"
            _write_profiles_h5(records, path, 3)
            for record in records:
                body, length = read_track_bytes(path, record["accession_id"])
                self.assertEqual(len(body), 3 * length * 4)
                np.testing.assert_array_equal(np.frombuffer(body, dtype="<f4").reshape(3, length), record["cal_probs_3"])


if __name__ == "__main__":
    unittest.main()
