import csv
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from prform_web.prediction import (
    _write_csv,
    _write_profiles_h5,
    build_results,
    normalize_prform_records,
    read_track_bytes,
)


class DownloadSchemaTests(unittest.TestCase):
    def test_exports_match_tracks_for_single_and_both_strands(self):
        for both_strands in (False, True):
            with self.subTest(both_strands=both_strands), tempfile.TemporaryDirectory() as tmp:
                view = {
                    "no_PRF_prob": np.array([0.7, 0.1], dtype=np.float32),
                    "minus1_PRF_prob": np.array([0.2, 0.6], dtype=np.float32),
                    "plus1_PRF_prob": np.array([0.1, 0.3], dtype=np.float32),
                    "top": [{"pos": 2, "type": -1}],
                }
                reverse = {
                    **view,
                    "minus1_PRF_prob": view["plus1_PRF_prob"],
                    "plus1_PRF_prob": view["minus1_PRF_prob"],
                    "top": [{"pos": 2, "type": 1}],
                }
                record = normalize_prform_records([{
                    **view, "accession_id": "synthetic", "length": 2, "strand": "+",
                    "fwd": view if both_strands else None,
                    "rev": reverse if both_strands else None,
                }], top_k=2)[0]
                ui_peak = build_results([record], "test")[0]["top_peaks"][0]
                # Stale summaries must not override the actual nucleotide tracks.
                record["sequence_prob"] = 0.99
                record["top"][0]["prob"] = 0.99
                record["top"][0]["minus1_PRF_prob"] = 0.99
                root = Path(tmp)
                _write_csv([record], root / "predictions.csv", 2)
                _write_profiles_h5([record], root / "predictions.h5", 2)
                with (root / "predictions.csv").open(newline="", encoding="utf-8") as stream:
                    reader = csv.DictReader(stream)
                    row = next(reader)
                    fields = set(reader.fieldnames)
                prefixes = ("", "fwd_", "rev_") if both_strands else ("",)
                expected = {"accession_id", "length", "strand"} | {
                    f"{prefix}top{k}_{key}"
                    for prefix in prefixes for k in (1, 2)
                    for key in ("pos", "minus1_PRF_prob", "plus1_PRF_prob", "type")
                }
                self.assertEqual(fields, expected)
                with h5py.File(root / "predictions.h5") as handle:
                    self.assertEqual(set(handle["records"]), expected)
                    for prefix in prefixes:
                        self.assertEqual(int(row[f"{prefix}top1_pos"]), 2)
                        self.assertEqual(int(row[f"{prefix}top2_pos"]), -1)
                        expected_probs = (0.3, 0.6) if prefix == "rev_" else (0.6, 0.3)
                        for key, value in zip(("minus1_PRF_prob", "plus1_PRF_prob"), expected_probs):
                            field = f"{prefix}top1_{key}"
                            self.assertAlmostEqual(float(row[field]), value, places=6)
                            self.assertAlmostEqual(float(handle[f"records/{field}"][0]), value, places=6)
                            self.assertTrue(np.isnan(float(row[f"{prefix}top2_{key}"])))
                            self.assertTrue(np.isnan(handle[f"records/{prefix}top2_{key}"][0]))
                    total = float(row["top1_minus1_PRF_prob"]) + float(row["top1_plus1_PRF_prob"])
                    self.assertAlmostEqual(total, ui_peak["prob"])
                body, length = read_track_bytes(root / "predictions.h5", "synthetic")
                self.assertEqual(length, 2)
                np.testing.assert_array_equal(
                    np.frombuffer(body, dtype="<f4").reshape(3, 2), record["cal_probs_3"]
                )


if __name__ == "__main__":
    unittest.main()
