from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np


_PREDICTOR = None


def get_predictor():
    global _PREDICTOR
    if _PREDICTOR is None:
        from prform import PRFormPredictor

        _PREDICTOR = PRFormPredictor()
    return _PREDICTOR


def run_prform(fasta_path: Path, output_dir: Path, top_k: int) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    predictor = get_predictor()
    records = predictor.predict_fasta(str(fasta_path), top_k=top_k)

    from prform.cli import _write_csv, _write_profiles_h5

    _write_csv(records, output_dir / "predictions.csv", top_k)
    _write_profiles_h5(records, output_dir / "predictions.h5", top_k)
    return records


def build_results(records: list[dict[str, Any]], job_id: str) -> list[dict[str, Any]]:
    payload_records: list[dict[str, Any]] = []
    for record in records:
        accession = record["accession_id"]
        top_peaks = []
        for peak in record["top"]:
            if int(peak["pos"]) < 1:
                continue
            top_peaks.append(
                {
                    "rank": len(top_peaks) + 1,
                    "pos": int(peak["pos"]),
                    "prob": _safe_float(peak["prob"]),
                    "type": int(peak["type"]),
                    "flank_minus1": _safe_float(peak["flank_minus1"]),
                    "flank_plus1": _safe_float(peak["flank_plus1"]),
                    "source": peak.get("source", "model"),
                }
            )
        payload_records.append(
            {
                "accession_id": accession,
                "length": int(record["length"]),
                "sequence_prob": _safe_float(record["sequence_prob"]),
                "top_peaks": top_peaks,
                "tracks_url": f"/api/jobs/{job_id}/records/{accession}/tracks",
                "sequence_url": f"/api/jobs/{job_id}/records/{accession}/sequence",
                "annotations": {
                    "annotation_url": f"/api/jobs/{job_id}/records/{accession}/annotation.gff",
                    "six_frame_url": f"/api/jobs/{job_id}/records/{accession}/sixframe.json",
                },
            }
        )
    return payload_records


def write_results_json(output_dir: Path, payload: dict[str, Any]) -> Path:
    path = output_dir / "results.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def read_track_bytes(h5_path: Path, accession_id: str) -> tuple[bytes, int]:
    arrays = []
    with h5py.File(h5_path, "r") as handle:
        group = handle[f"per_nucleotide/{accession_id}"]
        for key in ["no_PRF_prob", "minus1_PRF_prob", "plus1_PRF_prob", "flank_minus1", "flank_plus1"]:
            arrays.append(np.asarray(group[key], dtype="<f4"))
    length = int(arrays[0].shape[0])
    return b"".join(array.tobytes(order="C") for array in arrays), length


def _safe_float(value: Any) -> float | None:
    result = float(value)
    if np.isnan(result) or np.isinf(result):
        return None
    return result
