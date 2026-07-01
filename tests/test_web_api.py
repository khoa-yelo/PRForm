from __future__ import annotations

import gzip
import importlib
import json
import os
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient


REPO_ROOT = Path(__file__).resolve().parents[1]


def _reload_web_modules():
    for module_name in list(sys.modules):
        if module_name.startswith("prform_web"):
            del sys.modules[module_name]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'web.db').as_posix()}")
    monkeypatch.setenv("ARTIFACTS_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("TEMP_ROOT", str(tmp_path / "tmp"))
    monkeypatch.setenv("CELERY_TASK_ALWAYS_EAGER", "true")
    monkeypatch.setenv("CELERY_BROKER_URL", "memory://")
    monkeypatch.setenv("CELERY_RESULT_BACKEND", "cache+memory://")
    monkeypatch.setenv("FRONTEND_ORIGINS", "http://localhost:3000")
    _reload_web_modules()

    tasks = importlib.import_module("prform_web.tasks")
    monkeypatch.setattr(tasks, "run_prform", _fake_run_prform)
    monkeypatch.setattr(tasks, "run_prokka_annotation", _fake_run_prokka)
    monkeypatch.setattr(tasks, "build_six_frame_json", _fake_six_frame_json)
    monkeypatch.setattr(tasks, "seed_prf_products", lambda *args, **kwargs: None)

    main = importlib.import_module("prform_web.main")
    with TestClient(main.app) as test_client:
        yield test_client


def _fake_run_prform(fasta_path: Path, output_dir: Path, top_k: int):
    fasta_module = importlib.import_module("prform_web.fasta")
    fasta_records = fasta_module.parse_fasta_text(fasta_path.read_text(encoding="utf-8"))
    accession_id = fasta_records[0].accession_id
    length = fasta_records[0].length
    first_peak = min(4, length)
    second_peak = min(8, length)

    output_dir.mkdir(parents=True, exist_ok=True)
    records = [
        {
            "accession_id": accession_id,
            "length": length,
            "sequence_prob": 0.75,
            "top": [
                {"pos": first_peak, "prob": 0.8, "type": -1, "flank_minus1": 0.7, "flank_plus1": 0.1},
                {"pos": second_peak, "prob": 0.3, "type": 1, "flank_minus1": 0.2, "flank_plus1": 0.25},
            ][:top_k],
            "cal_probs_3": np.vstack(
                [
                    np.linspace(0.8, 0.2, length, dtype=np.float32),
                    np.linspace(0.1, 0.6, length, dtype=np.float32),
                    np.linspace(0.1, 0.2, length, dtype=np.float32),
                ]
            ),
            "flank_minus1": np.linspace(0.05, 0.55, length, dtype=np.float32),
            "flank_plus1": np.linspace(0.02, 0.22, length, dtype=np.float32),
        }
    ]
    (output_dir / "predictions.csv").write_text(
        "accession_id,length,sequence_prob,top1_pos,top1_prob,top1_type,top1_flank_minus1,top1_flank_plus1\n"
        f"{accession_id},{length},0.75,{first_peak},0.8,-1,0.7,0.1\n",
        encoding="utf-8",
    )
    with h5py.File(output_dir / "predictions.h5", "w") as handle:
        records_group = handle.create_group("records")
        records_group.create_dataset("accession_id", data=np.array([accession_id], dtype=object), dtype=h5py.string_dtype())
        records_group.create_dataset("length", data=np.array([length], dtype=np.int64))
        records_group.create_dataset("sequence_prob", data=np.array([0.75], dtype=np.float32))
        group = handle.create_group("per_nucleotide").create_group(accession_id)
        group.create_dataset("no_PRF_prob", data=records[0]["cal_probs_3"][0])
        group.create_dataset("minus1_PRF_prob", data=records[0]["cal_probs_3"][1])
        group.create_dataset("plus1_PRF_prob", data=records[0]["cal_probs_3"][2])
        group.create_dataset("flank_minus1", data=records[0]["flank_minus1"])
        group.create_dataset("flank_plus1", data=records[0]["flank_plus1"])
    return records


def _fake_run_prokka(fasta_path: Path, output_dir: Path, threads: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "prokka.gff"
    path.write_text("##gff-version 3\nseq1\tprokka\tCDS\t1\t12\t.\t+\t0\tID=cds1;Name=cds1\n", encoding="utf-8")
    return path


def _fake_six_frame_json(fasta_path: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "six_frame.fasta").write_text(">seq1_frame+1\nM*\n", encoding="utf-8")
    path = output_dir / "sixframe.json"
    path.write_text(
        json.dumps({"records": {"seq1": {"frames": {"+1": {"aa": "M*", "stops": [4], "orfs": []}}}}}),
        encoding="utf-8",
    )
    return path


def test_create_job_from_pasted_fasta_and_fetch_results(client: TestClient):
    response = client.post(
        "/api/jobs",
        data={
            "fasta_text": ">seq1\nATGAAATAATTT\n",
            "options": json.dumps({"run_prokka": True, "run_six_frame": True, "top_k": 2}),
        },
    )
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]

    status_response = client.get(f"/api/jobs/{job_id}")
    assert status_response.status_code == 200
    assert status_response.json()["status"] == "done"
    assert status_response.json()["stage"] == "done"

    results_response = client.get(f"/api/jobs/{job_id}/results")
    assert results_response.status_code == 200, results_response.text
    payload = results_response.json()
    assert payload["options"]["submission_mode"] == "predict"
    assert payload["options"]["top_k"] == 2
    assert payload["records"][0]["accession_id"] == "seq1"
    assert payload["records"][0]["top_peaks"][0]["type"] == -1
    assert set(["csv", "h5", "bundle", "annotation_gff", "six_frame"]).issubset(payload["downloads"])

    tracks_response = client.get(payload["records"][0]["tracks_url"])
    assert tracks_response.status_code == 200
    assert tracks_response.headers["x-track-order"] == "no_prf,minus1_prf,plus1_prf,flank_minus1,flank_plus1"
    assert tracks_response.headers["x-track-length"] == "12"
    assert len(tracks_response.content) == 12 * 5 * 4

    sequence_response = client.get(payload["records"][0]["sequence_url"])
    assert sequence_response.status_code == 200
    assert sequence_response.json()["sequence"] == "ATGAAATAATTT"


def test_create_job_from_gzipped_upload(client: TestClient):
    gzipped = gzip.compress(b">seq1\nATGAAATAATTT\n")
    response = client.post(
        "/api/jobs",
        data={"options": json.dumps({"run_prokka": False, "run_six_frame": False, "top_k": 1})},
        files={"fasta_file": ("input.fa.gz", gzipped, "application/gzip")},
    )
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]
    payload = client.get(f"/api/jobs/{job_id}/results").json()
    assert payload["options"]["submission_mode"] == "predict"
    assert payload["options"]["run_prokka"] is False
    assert "annotation_gff" not in payload["downloads"]


def test_create_job_with_uploaded_annotation_skips_prokka(client: TestClient, monkeypatch):
    tasks = importlib.import_module("prform_web.tasks")

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("Prokka should not run when an annotation file is uploaded.")

    monkeypatch.setattr(tasks, "run_prokka_annotation", _fail_if_called)

    response = client.post(
        "/api/jobs",
        data={"options": json.dumps({"run_prokka": True, "run_six_frame": False, "top_k": 1})},
        files={
            "fasta_file": ("input.fa", b">seq1\nATGAAATAATTT\n", "text/plain"),
            "annotation_file": (
                "input.gff",
                b"##gff-version 3\nseq1\tmanual\tCDS\t1\t12\t.\t+\t0\tID=cds1;Name=cds1\n",
                "text/plain",
            ),
        },
    )
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]

    payload = client.get(f"/api/jobs/{job_id}/results").json()
    assert payload["options"]["submission_mode"] == "predict"
    assert payload["options"]["run_prokka"] is False
    assert "annotation_gff" in payload["downloads"]

    annotation_response = client.get(payload["records"][0]["annotations"]["annotation_url"])
    assert annotation_response.status_code == 200
    assert "manual\tCDS" in annotation_response.text


def test_create_job_from_annotation_mode_with_embedded_fasta(client: TestClient, monkeypatch):
    tasks = importlib.import_module("prform_web.tasks")

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("Prokka should not run in curated annotation mode.")

    monkeypatch.setattr(tasks, "run_prokka_annotation", _fail_if_called)

    response = client.post(
        "/api/jobs",
        data={"options": json.dumps({"submission_mode": "annotated", "run_prokka": True, "run_six_frame": False, "top_k": 1})},
        files={
            "annotation_file": (
                "embedded.gff",
                b"##gff-version 3\nseq1\tmanual\tCDS\t1\t12\t.\t+\t0\tID=cds1;Name=cds1\n##FASTA\n>seq1\nATGAAATAATTT\n",
                "text/plain",
            ),
        },
    )
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]

    payload = client.get(f"/api/jobs/{job_id}/results").json()
    assert payload["options"]["submission_mode"] == "annotated"
    assert payload["options"]["run_prokka"] is False
    assert "annotation_gff" in payload["downloads"]
    sequence_response = client.get(payload["records"][0]["sequence_url"])
    assert sequence_response.status_code == 200
    assert sequence_response.json()["sequence"] == "ATGAAATAATTT"


def test_annotation_mode_can_use_bundled_matching_fasta(client: TestClient, monkeypatch):
    tasks = importlib.import_module("prform_web.tasks")

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("Prokka should not run in curated annotation mode.")

    monkeypatch.setattr(tasks, "run_prokka_annotation", _fail_if_called)

    response = client.post(
        "/api/jobs",
        data={"options": json.dumps({"submission_mode": "annotated", "run_prokka": True, "run_six_frame": False, "top_k": 1})},
        files={
            "annotation_file": (
                "GCA_031253115.1_ASM3125311v1_genomic.gff",
                (REPO_ROOT / "GCA_031253115.1_ASM3125311v1_genomic.gff").read_bytes(),
                "text/plain",
            ),
        },
    )
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]

    payload = client.get(f"/api/jobs/{job_id}/results").json()
    assert payload["options"]["submission_mode"] == "annotated"
    assert payload["records"][0]["accession_id"] == "MZ190138.1"
    assert payload["records"][0]["length"] == 29220
    assert payload["records"][0]["top_peaks"][0]["pos"] == 13248
    assert payload["records"][0]["top_peaks"][0]["type"] == -1
    assert payload["records"][0]["top_peaks"][0]["source"] == "gff_ribosomal_slippage"
    assert len(payload["records"][0]["top_peaks"]) == 1
    assert "annotation_gff" in payload["downloads"]


def test_annotation_mode_requires_gff_upload(client: TestClient):
    response = client.post(
        "/api/jobs",
        data={
            "fasta_text": ">seq1\nATGAAATAATTT\n",
            "options": json.dumps({"submission_mode": "annotated", "run_prokka": False, "run_six_frame": False, "top_k": 1}),
        },
    )
    assert response.status_code == 400
    assert "requires a GFF upload" in response.json()["detail"]


def test_annotation_mode_without_embedded_fasta_requires_matching_fasta(client: TestClient):
    response = client.post(
        "/api/jobs",
        data={"options": json.dumps({"submission_mode": "annotated", "run_prokka": False, "run_six_frame": False, "top_k": 1})},
        files={
            "annotation_file": (
                "input.gff",
                b"##gff-version 3\nseq1\tmanual\tCDS\t1\t12\t.\t+\t0\tID=cds1;Name=cds1\n",
                "text/plain",
            ),
        },
    )
    assert response.status_code == 400
    assert "no bundled matching FASTA was found" in response.json()["detail"]


def test_rejects_annotation_with_mismatched_sequence_ids(client: TestClient):
    response = client.post(
        "/api/jobs",
        data={"fasta_text": ">seq1\nATGAAATAATTT\n", "options": json.dumps({"run_prokka": False, "run_six_frame": False, "top_k": 1})},
        files={
            "annotation_file": (
                "input.gff",
                b"##gff-version 3\nother\tmanual\tCDS\t1\t12\t.\t+\t0\tID=cds1;Name=cds1\n",
                "text/plain",
            ),
        },
    )
    assert response.status_code == 400
    assert "sequence IDs do not match" in response.json()["detail"]


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({}, "Predict mode requires one FASTA input"),
        ({"fasta_text": ">bad/id\nACGT\n"}, "URL-safe"),
        ({"fasta_text": ">seq1\nACGTZ\n"}, "position 5"),
        ({"fasta_text": ">seq1\n" + ("A" * 500_001)}, "per-record limit"),
    ],
)
def test_rejects_invalid_submissions(client: TestClient, data: dict[str, str], expected: str):
    response = client.post("/api/jobs", data={**data, "options": "{}"})
    assert response.status_code == 400
    assert expected in response.json()["detail"]


def test_rejects_multiple_fasta_inputs(client: TestClient):
    response = client.post(
        "/api/jobs",
        data={"fasta_text": ">seq1\nATGAAATAATTT\n", "options": "{}"},
        files={"fasta_file": ("input.fa", b">seq1\nATGAAATAATTT\n", "text/plain")},
    )
    assert response.status_code == 400
    assert "at most one FASTA input" in response.json()["detail"]


def test_expired_done_job_returns_410(client: TestClient):
    database = importlib.import_module("prform_web.database")
    models = importlib.import_module("prform_web.models")
    settings = importlib.import_module("prform_web.settings").get_settings()
    db = database.SessionLocal()
    try:
        output_dir = settings.artifacts_root / "expired-job"
        output_dir.mkdir(parents=True, exist_ok=True)
        job = models.Job(
            public_id="expired_job",
            state=models.JobState.done,
            stage="done",
            progress=100,
            options={"run_prokka": False, "run_six_frame": False, "top_k": 1},
            input_filename="input.fasta",
            input_path=str(output_dir / "input.fasta"),
            output_dir=str(output_dir),
            client_ip="testclient",
            run_prokka=False,
            run_six_frame=False,
            top_k=1,
            expires_at=models.utcnow(),
        )
        db.add(job)
        db.commit()
    finally:
        db.close()

    response = client.get("/api/jobs/expired_job")
    assert response.status_code == 410
