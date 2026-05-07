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


def test_predict_fasta_smoke():
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "toy.fa")
        _toy_fasta(fa, n_records=2, length=400)

        predictor = PRFormPredictor(device="cpu", batch_size=2)
        records = predictor.predict_fasta(fa, top_k=3)

        assert len(records) == 2
        for r in records:
            assert r["length"] == 400
            assert r["raw_probs_3"].shape == (3, 400)
            assert r["cal_probs_3"].shape == (3, 400)
            assert r["flank_minus1"].shape == (400,)
            assert r["flank_plus1"].shape == (400,)
            assert 0.0 <= r["sequence_prob"] <= 1.0
            assert len(r["top"]) == 3
            for t in r["top"]:
                assert t["type"] in (-1, 0, 1)
                assert 1 <= t["pos"] <= 400 or t["pos"] == -1
