import numpy as np

from prform.predictor import _find_top_k


def test_find_top_k_returns_separated_peaks_not_adjacent_bases():
    probs = np.zeros(120, dtype=np.float32)
    probs[50] = 0.91
    probs[53] = 0.90
    probs[56] = 0.89
    probs[95] = 0.72
    types = np.full(120, -1, dtype=np.int8)

    peaks = _find_top_k(probs, types, k=2, min_distance=30)

    assert [peak["pos"] for peak in peaks] == [51, 96]
