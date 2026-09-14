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


def run_prform(
    fasta_path: Path,
    output_dir: Path,
    top_k: int,
    *,
    both_strands: bool = False,
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    predictor = get_predictor()
    published_records = predictor.predict_fasta(
        str(fasta_path),
        top_k=top_k,
        both_strands=both_strands,
    )
    records = normalize_prform_records(published_records, top_k=top_k)

    _write_csv(records, output_dir / "predictions.csv", top_k)
    _write_profiles_h5(records, output_dir / "predictions.h5", top_k)
    return records


def normalize_prform_records(records: list[dict[str, Any]], *, top_k: int) -> list[dict[str, Any]]:
    """Adapt published ``prform`` output to the web artifact contract.

    The web originally shipped with PRForm 0.1.5, whose public predictor
    returned a calibrated sequence score, flank tracks, and legacy peak keys.
    PRForm 0.2.1 exposes the three model tracks directly instead.  Keep the
    browser/API contract stable while using the published package: the legacy
    ``sequence_prob`` field is the maximum per-site PRF score (P(-1) + P(+1)),
    and unavailable flank values are represented by NaN/JSON null.
    """
    normalized: list[dict[str, Any]] = []
    for record in records:
        if _is_legacy_record(record):
            legacy_record = dict(record)
            legacy_record["strand"] = _normalize_strand(record.get("strand"))
            legacy_record.setdefault("fwd", None)
            legacy_record.setdefault("rev", None)
            legacy_record.setdefault("sequence_prob_kind", "legacy_sequence_probability")
            normalized.append(legacy_record)
        else:
            normalized.append(_adapt_pypi_record(record, top_k=top_k))
    return normalized


def _is_legacy_record(record: dict[str, Any]) -> bool:
    return all(key in record for key in ("sequence_prob", "cal_probs_3", "flank_minus1", "flank_plus1"))


def _adapt_pypi_record(record: dict[str, Any], *, top_k: int) -> dict[str, Any]:
    payload = _adapt_pypi_view(record, top_k=top_k)
    length = int(payload["cal_probs_3"].shape[1])

    try:
        reported_length = int(record.get("length", length))
    except (TypeError, ValueError) as exc:
        raise ValueError("PRForm returned an invalid record length.") from exc
    if reported_length != length:
        raise ValueError(
            f"PRForm returned length {reported_length} but probability tracks contain {length} positions."
        )

    return {
        "accession_id": str(record.get("accession_id", "")),
        "length": length,
        "strand": _normalize_strand(record.get("strand")),
        "probability_strand": _normalize_strand(record.get("strand")),
        "sequence_prob_kind": "max_per_position_prf",
        **payload,
        "fwd": _adapt_optional_pypi_view(record.get("fwd"), top_k=top_k, expected_length=length),
        "rev": _adapt_optional_pypi_view(record.get("rev"), top_k=top_k, expected_length=length),
    }


def _adapt_optional_pypi_view(raw_view: Any, *, top_k: int, expected_length: int) -> dict[str, Any] | None:
    if raw_view is None:
        return None
    if not isinstance(raw_view, dict):
        raise ValueError("PRForm returned an invalid strand view.")
    view = _adapt_pypi_view(raw_view, top_k=top_k)
    if int(view["cal_probs_3"].shape[1]) != expected_length:
        raise ValueError("PRForm returned strand views with inconsistent track lengths.")
    return view


def _adapt_pypi_view(record: dict[str, Any], *, top_k: int) -> dict[str, Any]:
    no_prf = _track_from_record(record, "no_PRF_prob")
    minus1 = _track_from_record(record, "minus1_PRF_prob")
    plus1 = _track_from_record(record, "plus1_PRF_prob")
    length = int(no_prf.size)
    if length < 1:
        raise ValueError("PRForm returned an empty probability track for a non-empty FASTA record.")
    if minus1.size != length or plus1.size != length:
        raise ValueError("PRForm returned probability tracks with inconsistent lengths.")

    site_scores = minus1 + plus1
    finite_scores = site_scores[np.isfinite(site_scores)]
    max_site_score = float(np.max(finite_scores)) if finite_scores.size else float("nan")
    return {
        "cal_probs_3": np.stack((no_prf, minus1, plus1)),
        "flank_minus1": np.full(length, np.nan, dtype=np.float32),
        "flank_plus1": np.full(length, np.nan, dtype=np.float32),
        "sequence_prob": max_site_score,
        "top": _adapt_pypi_peaks(record.get("top"), minus1, plus1, top_k=top_k),
    }


def _track_from_record(record: dict[str, Any], key: str) -> np.ndarray:
    if key not in record:
        raise ValueError(f"Installed PRForm returned an unsupported record schema: missing '{key}'.")
    track = np.asarray(record[key], dtype=np.float32)
    if track.ndim != 1:
        raise ValueError(f"Installed PRForm returned a non-vector '{key}' track.")
    return track


def _adapt_pypi_peaks(raw_peaks: Any, minus1: np.ndarray, plus1: np.ndarray, *, top_k: int) -> list[dict[str, Any]]:
    peaks = raw_peaks if isinstance(raw_peaks, list) else []
    adapted = [_adapt_pypi_peak(peak, minus1, plus1) for peak in peaks[:top_k]]
    while len(adapted) < top_k:
        adapted.append(_empty_peak())
    return adapted


def _adapt_pypi_peak(raw_peak: Any, minus1: np.ndarray, plus1: np.ndarray) -> dict[str, Any]:
    if not isinstance(raw_peak, dict):
        return _empty_peak()

    try:
        pos = int(raw_peak.get("pos", -1))
    except (TypeError, ValueError):
        return _empty_peak()
    if pos < 1 or pos > minus1.size:
        return _empty_peak()

    minus_prob = _float_or_nan(raw_peak.get("minus1_PRF_prob", minus1[pos - 1]))
    plus_prob = _float_or_nan(raw_peak.get("plus1_PRF_prob", plus1[pos - 1]))
    raw_type = raw_peak.get("type")
    if isinstance(raw_type, bool) or raw_type not in (-1, 0, 1):
        raise ValueError("PRForm returned a candidate without a valid class (-1, 0, or 1).")
    peak_type = int(raw_type)

    return {
        "pos": pos,
        "prob": minus_prob + plus_prob,
        "minus1_PRF_prob": minus_prob,
        "plus1_PRF_prob": plus_prob,
        "type": peak_type,
        "flank_minus1": float("nan"),
        "flank_plus1": float("nan"),
        "source": raw_peak.get("source", "model"),
    }


def _empty_peak() -> dict[str, Any]:
    return {
        "pos": -1,
        "prob": float("nan"),
        "minus1_PRF_prob": float("nan"),
        "plus1_PRF_prob": float("nan"),
        "type": 0,
        "flank_minus1": float("nan"),
        "flank_plus1": float("nan"),
        "source": "model",
    }


def _float_or_nan(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _normalize_strand(value: Any) -> str:
    return "-" if value == "-" else "+"


def _has_strand_views(records: list[dict[str, Any]]) -> bool:
    return any(record.get("fwd") is not None or record.get("rev") is not None for record in records)


def _strand_peak_fields(top_k: int) -> list[str]:
    fields: list[str] = []
    for prefix in ("fwd", "rev"):
        for k in range(1, top_k + 1):
            fields += [
                f"{prefix}_top{k}_pos",
                f"{prefix}_top{k}_minus1_PRF_prob",
                f"{prefix}_top{k}_plus1_PRF_prob",
                f"{prefix}_top{k}_type",
            ]
    return fields


def _peaks_for_view(record: dict[str, Any], name: str, top_k: int) -> list[dict[str, Any]]:
    view = record.get(name)
    if not isinstance(view, dict):
        return [_empty_peak() for _ in range(top_k)]
    peaks = list(view.get("top", []))[:top_k]
    return peaks + [_empty_peak() for _ in range(max(0, top_k - len(peaks)))]


def _write_csv(records: list[dict[str, Any]], path: Path, top_k: int) -> None:
    if not records:
        raise ValueError("No records to write; input FASTA produced no usable sequences.")

    both_strands = _has_strand_views(records)
    fields = ["accession_id", "length", "strand"]
    for k in range(1, top_k + 1):
        fields += [
            f"top{k}_pos",
            f"top{k}_minus1_PRF_prob",
            f"top{k}_plus1_PRF_prob",
            f"top{k}_type",
        ]
    if both_strands:
        fields += _strand_peak_fields(top_k)

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {
                "accession_id": record["accession_id"],
                "length": record["length"],
                "strand": _normalize_strand(record.get("strand")),
            }
            for k in range(1, top_k + 1):
                peak = _export_peak(record, record["top"][k - 1])
                for key, value in peak.items():
                    row[f"top{k}_{key}"] = value
            if both_strands:
                for prefix in ("fwd", "rev"):
                    for k, peak in enumerate(_peaks_for_view(record, prefix, top_k), start=1):
                        peak = _export_peak(record.get(prefix) or {}, peak)
                        row[f"{prefix}_top{k}_pos"] = peak["pos"]
                        row[f"{prefix}_top{k}_minus1_PRF_prob"] = peak["minus1_PRF_prob"]
                        row[f"{prefix}_top{k}_plus1_PRF_prob"] = peak["plus1_PRF_prob"]
                        row[f"{prefix}_top{k}_type"] = peak["type"]
            writer.writerow(row)


def _export_peak(view: dict[str, Any], peak: dict[str, Any]) -> dict[str, Any]:
    """Use the same per-position tracks as the UI, not legacy summary scores."""
    position = int(peak["pos"])
    _, minus1, plus1 = _class_probabilities_at_position(view, position)
    return {
        "pos": position,
        "minus1_PRF_prob": _float_or_nan(minus1),
        "plus1_PRF_prob": _float_or_nan(plus1),
        "type": peak["type"],
    }


def _write_profiles_h5(records: list[dict[str, Any]], path: Path, top_k: int) -> None:
    accession_ids = [record["accession_id"] for record in records]
    if len(set(accession_ids)) != len(accession_ids):
        raise ValueError("Duplicate FASTA record IDs are not supported in HDF5 output.")

    both_strands = _has_strand_views(records)
    with h5py.File(path, "w") as handle:
        records_group = handle.create_group("records")
        string_dtype = h5py.special_dtype(vlen=str)
        records_group.create_dataset("accession_id", data=np.array(accession_ids, dtype=object), dtype=string_dtype)
        records_group.create_dataset("length", data=np.asarray([record["length"] for record in records], dtype=np.int64))
        records_group.create_dataset(
            "strand",
            data=np.array([_normalize_strand(record.get("strand")) for record in records], dtype=object),
            dtype=string_dtype,
        )
        for k in range(1, top_k + 1):
            peaks = [_export_peak(record, record["top"][k - 1]) for record in records]
            for key, dtype in [
                ("pos", np.int64),
                ("minus1_PRF_prob", np.float32),
                ("plus1_PRF_prob", np.float32),
                ("type", np.int8),
            ]:
                records_group.create_dataset(
                    f"top{k}_{key}",
                    data=np.asarray([peak[key] for peak in peaks], dtype=dtype),
                )
        if both_strands:
            for prefix in ("fwd", "rev"):
                per_record_peaks = [
                    [_export_peak(record.get(prefix) or {}, peak) for peak in _peaks_for_view(record, prefix, top_k)]
                    for record in records
                ]
                for k in range(1, top_k + 1):
                    for key, dtype in [
                        ("pos", np.int64),
                        ("minus1_PRF_prob", np.float32),
                        ("plus1_PRF_prob", np.float32),
                        ("type", np.int8),
                    ]:
                        records_group.create_dataset(
                            f"{prefix}_top{k}_{key}",
                            data=np.asarray([peaks[k - 1][key] for peaks in per_record_peaks], dtype=dtype),
                        )

        per_nucleotide_group = handle.create_group("per_nucleotide")
        for record in records:
            calibrated = record["cal_probs_3"]
            record_group = per_nucleotide_group.create_group(record["accession_id"])
            record_group.create_dataset("no_PRF_prob", data=calibrated[0].astype(np.float32))
            record_group.create_dataset("minus1_PRF_prob", data=calibrated[1].astype(np.float32))
            record_group.create_dataset("plus1_PRF_prob", data=calibrated[2].astype(np.float32))
            if both_strands:
                for name in ("fwd", "rev"):
                    view = record.get(name)
                    if not isinstance(view, dict):
                        continue
                    view_group = record_group.create_group(name)
                    view_tracks = view["cal_probs_3"]
                    view_group.create_dataset("no_PRF_prob", data=view_tracks[0].astype(np.float32))
                    view_group.create_dataset("minus1_PRF_prob", data=view_tracks[1].astype(np.float32))
                    view_group.create_dataset("plus1_PRF_prob", data=view_tracks[2].astype(np.float32))


def build_results(records: list[dict[str, Any]], job_id: str) -> list[dict[str, Any]]:
    payload_records: list[dict[str, Any]] = []
    for record in records:
        accession = record["accession_id"]
        score_kind = record.get("sequence_prob_kind", "unknown")
        modern_scores = score_kind == "max_per_position_prf"
        annotated = any(peak.get("source") == "gff_ribosomal_slippage" for peak in record["top"])
        probability_strand = record.get("probability_strand")
        selected_view = record.get("rev" if record.get("strand") == "-" else "fwd")
        if isinstance(selected_view, dict) and record.get("cal_probs_3") is selected_view.get("cal_probs_3"):
            probability_strand = _normalize_strand(record.get("strand"))
        if annotated and not modern_scores:
            score_kind = "unknown"
        sequence_score = _maximum_prf_probability(record) if modern_scores else _safe_float(record.get("sequence_prob"))
        top_peaks = []
        for peak in record["top"]:
            position = int(peak["pos"])
            if position < 1 or position > int(record["length"]):
                continue
            no_prf_prob, minus1_prf_prob, plus1_prf_prob = _class_probabilities_at_position(
                record,
                position,
            )
            top_peaks.append(
                {
                    "rank": len(top_peaks) + 1,
                    "pos": position,
                    "prob": (
                        _combined_probability(minus1_prf_prob, plus1_prf_prob)
                        if modern_scores else _safe_float(peak.get("prob"))
                    ),
                    "no_PRF_prob": no_prf_prob,
                    "minus1_PRF_prob": minus1_prf_prob,
                    "plus1_PRF_prob": plus1_prf_prob,
                    "type": int(peak["type"]),
                    "flank_minus1": None if modern_scores else _safe_float(peak.get("flank_minus1")),
                    "flank_plus1": None if modern_scores else _safe_float(peak.get("flank_plus1")),
                    "source": peak.get("source", "model"),
                }
            )
        payload_records.append(
            {
                "accession_id": accession,
                "length": int(record["length"]),
                "strand": _normalize_strand(record.get("strand")),
                "sequence_prob": sequence_score,
                "sequence_prob_kind": score_kind,
                "probability_strand": probability_strand if probability_strand in ("+", "-") else None,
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


def _combined_probability(minus1: float | None, plus1: float | None) -> float | None:
    return None if minus1 is None or plus1 is None else minus1 + plus1


def _maximum_prf_probability(record: dict[str, Any]) -> float | None:
    """Serialize the displayed tracks, excluding annotation compatibility sentinels."""
    tracks = np.asarray(record.get("cal_probs_3", []), dtype=np.float32)
    if tracks.ndim != 2 or tracks.shape[0] != 3:
        return None
    scores = tracks[1] + tracks[2]
    finite_scores = scores[np.isfinite(scores)]
    return float(np.max(finite_scores)) if finite_scores.size else None


def _class_probabilities_at_position(
    record: dict[str, Any],
    position: int,
) -> tuple[float | None, float | None, float | None]:
    """Return the three PRForm class probabilities at a 1-based position."""
    tracks = np.asarray(record.get("cal_probs_3", []), dtype=np.float32)
    index = position - 1
    if tracks.ndim != 2 or tracks.shape[0] != 3 or index < 0 or index >= tracks.shape[1]:
        return None, None, None
    return (
        _safe_float(tracks[0, index]),
        _safe_float(tracks[1, index]),
        _safe_float(tracks[2, index]),
    )


def write_results_json(output_dir: Path, payload: dict[str, Any]) -> Path:
    path = output_dir / "results.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def read_track_bytes(h5_path: Path, accession_id: str) -> tuple[bytes, int]:
    arrays = []
    with h5py.File(h5_path, "r") as handle:
        group = handle[f"per_nucleotide/{accession_id}"]
        for key in ["no_PRF_prob", "minus1_PRF_prob", "plus1_PRF_prob"]:
            arrays.append(np.asarray(group[key], dtype="<f4"))
    length = int(arrays[0].shape[0])
    return b"".join(array.tobytes(order="C") for array in arrays), length


def _safe_float(value: Any) -> float | None:
    result = _float_or_nan(value)
    if np.isnan(result) or np.isinf(result):
        return None
    return result
