"""End-to-end smoke test: synthetic FASTA -> predict -> sanity-check shapes."""

import os
import tempfile

import numpy as np

from prform import PRFormPredictor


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
        assert header[2:] == [f"top{k}_{f}" for k in (1, 2, 3)
                              for f in ("pos", "prob", "type")]

        with h5py.File(os.path.join(out, "predictions.h5")) as f:
            assert set(f["records"].keys()) == {
                "accession_id", "length",
                *(f"top{k}_{s}" for k in (1, 2, 3)
                  for s in ("pos", "prob", "type")),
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
            for f in ("pos", "prob", "type")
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
            # Forward-strand score is preserved and the winner is the max.
            assert b["sequence_prob_fwd"] == f["sequence_prob"]
            assert b["sequence_prob"] >= f["sequence_prob"]
            assert b["sequence_prob"] == max(b["sequence_prob_fwd"],
                                             b["sequence_prob_rev"])
            # Tracks stay in forward-genome coordinates either way.
            assert b["cal_probs_3"].shape == (3, 400)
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
            assert r["length"] == 400
            assert r["cal_probs_3"].shape == (3, 400)
            assert r["flank_minus1"].shape == (400,)
            assert r["flank_plus1"].shape == (400,)
            assert 0.0 <= r["sequence_prob"] <= 1.0
            assert r["strand"] == "+"
            assert r["sequence_prob_fwd"] == r["sequence_prob"]
            assert np.isnan(r["sequence_prob_rev"])
            assert len(r["top"]) == 3
            for t in r["top"]:
                assert t["type"] in (-1, 0, 1)
                assert 1 <= t["pos"] <= 400 or t["pos"] == -1
