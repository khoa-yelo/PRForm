from __future__ import annotations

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


class PublishedPackageCompatibilityTests(unittest.TestCase):
    def test_v021_record_keeps_a_visible_type_zero_peak_and_three_tracks(self) -> None:
        published_record = {
            "accession_id": "no_prf",
            "length": 4,
            "no_PRF_prob": np.array([0.93, 0.70, 0.70, 0.65], dtype=np.float32),
            "minus1_PRF_prob": np.array([0.04, 0.20, 0.05, 0.15], dtype=np.float32),
            "plus1_PRF_prob": np.array([0.03, 0.10, 0.25, 0.20], dtype=np.float32),
            "top": [
                {"pos": 3, "minus1_PRF_prob": 0.05, "plus1_PRF_prob": 0.25, "type": 1},
                {"pos": 2, "minus1_PRF_prob": 0.20, "plus1_PRF_prob": 0.10, "type": 0},
            ],
        }

        records = normalize_prform_records([published_record], top_k=3)
        record = records[0]

        self.assertEqual(record["length"], 4)
        self.assertAlmostEqual(record["sequence_prob"], 0.35, places=6)
        self.assertEqual([peak["pos"] for peak in record["top"]], [3, 2, -1])
        self.assertEqual(record["top"][1]["type"], 0)
        self.assertTrue(np.isnan(record["top"][0]["flank_minus1"]))

        payload = build_results(records, "job-1")
        self.assertEqual(payload[0]["top_peaks"][1]["type"], 0)
        self.assertIsNone(payload[0]["top_peaks"][0]["flank_minus1"])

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


if __name__ == "__main__":
    unittest.main()
