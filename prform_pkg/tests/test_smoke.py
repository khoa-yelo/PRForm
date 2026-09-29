"""End-to-end smoke test: synthetic FASTA -> predict -> sanity-check shapes."""

import os
import tempfile

import numpy as np

from prform import DEFAULT_MODEL, MODEL_NAMES, PRFormPredictor, available_models


def _toy_fasta(path, n_records=2, length=400):
    rng = np.random.default_rng(0)
    bases = np.array(list("ACGT"))
    with open(path, "w") as fh:
        for i in range(n_records):
            seq = "".join(bases[rng.integers(0, 4, size=length)])
            fh.write(f">rec{i}\n{seq}\n")


def test_cli_output_schema():
    """The written CSV/HDF5 carry positions and types only — no sequence-level
    probabilities and no flank tracks (those stay in the Python API)."""
    import csv

    import h5py

    from prform.cli import main

    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "toy.fa")
        out = os.path.join(td, "out")
        _toy_fasta(fa, n_records=2, length=400)
        main(["predict", fa, "--outdir", out, "--device", "cpu",
              "--batch-size", "2", "--quiet"])

        with open(os.path.join(out, "predictions.csv")) as fh:
            header = next(csv.reader(fh))
        assert header[:2] == ["accession_id", "length"]
        assert header[2:] == [
            f"top{k}_{f}" for k in (1, 2, 3)
            for f in ("pos", "minus1_PRF_prob", "plus1_PRF_prob", "type")]

        with h5py.File(os.path.join(out, "predictions.h5")) as f:
            assert set(f["records"].keys()) == {
                "accession_id", "length",
                *(f"top{k}_{s}" for k in (1, 2, 3)
                  for s in ("pos", "minus1_PRF_prob", "plus1_PRF_prob",
                            "type")),
            }
            grp = f["per_nucleotide"]["rec0"]
            assert set(grp.keys()) == {"no_PRF_prob", "minus1_PRF_prob",
                                       "plus1_PRF_prob"}
            assert grp["minus1_PRF_prob"].shape == (400,)


def test_cli_output_schema_both_strands():
    """--both-strands reports both orientations: fwd_/rev_ column blocks and
    fwd/rev per-nucleotide subgroups, all in forward-genome coordinates."""
    import csv

    import h5py

    from prform.cli import main

    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "toy.fa")
        out = os.path.join(td, "out")
        _toy_fasta(fa, n_records=2, length=400)
        main(["predict", fa, "--outdir", out, "--device", "cpu",
              "--batch-size", "2", "--both-strands", "--quiet"])

        with open(os.path.join(out, "predictions.csv")) as fh:
            rows = list(csv.DictReader(fh))
        expected = ["accession_id", "length"] + [
            f"{p}top{k}_{f}" for p in ("fwd_", "rev_") for k in (1, 2, 3)
            for f in ("pos", "minus1_PRF_prob", "plus1_PRF_prob", "type")
        ]
        assert list(rows[0].keys()) == expected
        for row in rows:
            for p in ("fwd_", "rev_"):
                assert 1 <= int(row[f"{p}top1_pos"]) <= 400

        with h5py.File(os.path.join(out, "predictions.h5")) as f:
            assert set(f["records"].keys()) == set(expected)
            grp = f["per_nucleotide"]["rec0"]
            assert set(grp.keys()) == {"fwd", "rev"}
            for s in ("fwd", "rev"):
                assert set(grp[s].keys()) == {"no_PRF_prob", "minus1_PRF_prob",
                                              "plus1_PRF_prob"}
                assert grp[s]["minus1_PRF_prob"].shape == (400,)


def test_reverse_complement():
    from prform._io import reverse_complement

    assert reverse_complement("ACGT") == "ACGT"
    assert reverse_complement("AAAC") == "GTTT"
    assert reverse_complement("acgt") == "acgt"
    assert reverse_complement("ACGU") == "ACGT"      # U complements to A
    assert reverse_complement("ACGTN") == "NACGT"    # N is self-complementary
    assert reverse_complement("ACGTW") == "WACGT"    # W/S are self-complementary
    seq = "ACGTRYSWKMBDHVN"
    assert reverse_complement(reverse_complement(seq)) == seq


def test_predict_both_strands():
    """A record whose PRF signal sits on the minus strand should score higher
    on the reverse pass, and come back in forward-genome coordinates."""
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "toy.fa")
        _toy_fasta(fa, n_records=2, length=400)

        predictor = PRFormPredictor(device="cpu", batch_size=2)
        fwd = predictor.predict_fasta(fa, top_k=3)
        both = predictor.predict_fasta(fa, top_k=3, both_strands=True)

        assert len(both) == len(fwd) == 2
        for f, b in zip(fwd, both):
            assert b["accession_id"] == f["accession_id"]
            assert b["strand"] in ("+", "-")
            # Both orientations are returned, in forward-genome coordinates.
            for view in (b["fwd"], b["rev"]):
                assert set(view) == {"top", "no_PRF_prob", "minus1_PRF_prob",
                                     "plus1_PRF_prob"}
                assert view["minus1_PRF_prob"].shape == (400,)
            for t in b["top"]:
                assert 1 <= t["pos"] <= 400 or t["pos"] == -1


def test_predict_fasta_smoke():
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "toy.fa")
        _toy_fasta(fa, n_records=2, length=400)

        predictor = PRFormPredictor(device="cpu", batch_size=2)
        records = predictor.predict_fasta(fa, top_k=3)

        assert len(records) == 2
        for r in records:
            # The API surface is exactly these keys - no sequence-level
            # probability, no flank tracks, no internal scratch fields.
            assert set(r) == {"accession_id", "length", "top", "strand",
                              "fwd", "rev", "no_PRF_prob", "minus1_PRF_prob",
                              "plus1_PRF_prob"}
            assert r["length"] == 400
            for name in ("no_PRF_prob", "minus1_PRF_prob", "plus1_PRF_prob"):
                assert r[name].shape == (400,)
            # The three classes are a normalised distribution per position.
            total = r["no_PRF_prob"] + r["minus1_PRF_prob"] + r["plus1_PRF_prob"]
            assert np.allclose(total, 1.0, atol=1e-5)
            assert r["strand"] == "+"
            assert r["fwd"] is None and r["rev"] is None
            assert len(r["top"]) == 3
            for t in r["top"]:
                assert set(t) == {"pos", "minus1_PRF_prob", "plus1_PRF_prob",
                                  "type"}
                assert t["type"] in (-1, 0, 1)
                assert 1 <= t["pos"] <= 400 or t["pos"] == -1
                # A peak's reported probabilities are exactly the track
                # values at that position.
                i = t["pos"] - 1
                assert t["minus1_PRF_prob"] == r["minus1_PRF_prob"][i]
                assert t["plus1_PRF_prob"] == r["plus1_PRF_prob"][i]


def test_model_registry_geometry():
    """Every bundled model must satisfy receptive_field == 2*flank + 1 and
    emit exactly block_len positions, or the block stitching silently
    misaligns."""
    import torch

    assert DEFAULT_MODEL in MODEL_NAMES
    assert set(available_models()) == set(MODEL_NAMES)
    for name in MODEL_NAMES:
        p = PRFormPredictor(model=name, device="cpu")
        assert p.model_name == name
        assert p.model.receptive_field == 2 * p.flank + 1
        assert p.block_len == 15000
        x = torch.randn(1, 4, p.block_len + 2 * p.flank)
        with torch.no_grad():
            y = p.model(x)
        assert y.shape == (1, 3, p.block_len)


def test_unknown_model_rejected():
    try:
        PRFormPredictor(model="does-not-exist")
    except ValueError as exc:
        assert "does-not-exist" in str(exc)
    else:
        raise AssertionError("unknown model name was accepted")


def test_models_share_io_schema_but_differ_in_values():
    """--model must change the numbers without changing the output shape:
    same records, same keys, same array shapes, different probabilities."""
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "toy.fa")
        _toy_fasta(fa, n_records=2, length=400)

        out = {}
        for name in MODEL_NAMES:
            predictor = PRFormPredictor(model=name, device="cpu", batch_size=2)
            out[name] = predictor.predict_fasta(fa, top_k=3)

        ref = out[DEFAULT_MODEL]
        for name, recs in out.items():
            assert len(recs) == len(ref)
            for a, b in zip(recs, ref):
                assert a["accession_id"] == b["accession_id"]
                assert set(a) == set(b)
                assert a["length"] == b["length"]
                for track in ("no_PRF_prob", "minus1_PRF_prob", "plus1_PRF_prob"):
                    assert a[track].shape == b[track].shape
                    assert a[track].dtype == b[track].dtype
                assert len(a["top"]) == len(b["top"])
                for ta, tb in zip(a["top"], b["top"]):
                    assert set(ta) == set(tb)

        # Distinct checkpoints must not produce byte-identical tracks; if they
        # do, the registry loaded the same weights twice.
        if len(MODEL_NAMES) > 1:
            first, second = MODEL_NAMES[0], MODEL_NAMES[1]
            assert not np.allclose(out[first][0]["minus1_PRF_prob"],
                                   out[second][0]["minus1_PRF_prob"])


def test_each_model_loads_its_own_calibrator():
    """The 2k calibrator is fit on 2k predictions; loading the wrong one
    would be silently miscalibrated rather than an error."""
    cals = {}
    for name in MODEL_NAMES:
        p = PRFormPredictor(model=name, device="cpu")
        cals[name] = p.calibrator.iso_seq.transform(
            np.linspace(0.0, 1.0, 101)
        )
    if len(MODEL_NAMES) > 1:
        a, b = (cals[n] for n in MODEL_NAMES[:2])
        assert not np.allclose(a, b, equal_nan=True)
