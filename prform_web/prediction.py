from __future__ import annotations

import csv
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

    _write_csv(records, output_dir / "predictions.csv", top_k)
    _write_profiles_h5(records, output_dir / "predictions.h5", top_k)
    return records


def _write_csv(records: list[dict[str, Any]], path: Path, top_k: int) -> None:
    if not records:
        raise ValueError("No records to write; input FASTA produced no usable sequences.")

    fields = ["accession_id", "length", "sequence_prob"]
    for k in range(1, top_k + 1):
        fields += [
            f"top{k}_pos",
            f"top{k}_prob",
            f"top{k}_type",
            f"top{k}_flank_minus1",
            f"top{k}_flank_plus1",
        ]

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {
                "accession_id": record["accession_id"],
                "length": record["length"],
                "sequence_prob": record["sequence_prob"],
            }
            for k in range(1, top_k + 1):
                peak = record["top"][k - 1]
                row[f"top{k}_pos"] = peak["pos"]
                row[f"top{k}_prob"] = peak["prob"]
                row[f"top{k}_type"] = peak["type"]
                row[f"top{k}_flank_minus1"] = peak["flank_minus1"]
                row[f"top{k}_flank_plus1"] = peak["flank_plus1"]
            writer.writerow(row)


def _write_profiles_h5(records: list[dict[str, Any]], path: Path, top_k: int) -> None:
    accession_ids = [record["accession_id"] for record in records]
    if len(set(accession_ids)) != len(accession_ids):
        raise ValueError("Duplicate FASTA record IDs are not supported in HDF5 output.")

    with h5py.File(path, "w") as handle:
        records_group = handle.create_group("records")
        string_dtype = h5py.special_dtype(vlen=str)
        records_group.create_dataset("accession_id", data=np.array(accession_ids, dtype=object), dtype=string_dtype)
        records_group.create_dataset("length", data=np.asarray([record["length"] for record in records], dtype=np.int64))
        records_group.create_dataset(
            "sequence_prob",
            data=np.asarray([record["sequence_prob"] for record in records], dtype=np.float32),
        )
        for k in range(1, top_k + 1):
            for key, dtype in [
                ("pos", np.int64),
                ("prob", np.float32),
                ("type", np.int8),
                ("flank_minus1", np.float32),
                ("flank_plus1", np.float32),
            ]:
                records_group.create_dataset(
                    f"top{k}_{key}",
                    data=np.asarray([record["top"][k - 1][key] for record in records], dtype=dtype),
                )

        per_nucleotide_group = handle.create_group("per_nucleotide")
        for record in records:
            calibrated = record["cal_probs_3"]
            record_group = per_nucleotide_group.create_group(record["accession_id"])
            record_group.create_dataset("no_PRF_prob", data=calibrated[0].astype(np.float32))
            record_group.create_dataset("minus1_PRF_prob", data=calibrated[1].astype(np.float32))
            record_group.create_dataset("plus1_PRF_prob", data=calibrated[2].astype(np.float32))
            record_group.create_dataset("flank_minus1", data=record["flank_minus1"].astype(np.float32))
            record_group.create_dataset("flank_plus1", data=record["flank_plus1"].astype(np.float32))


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
