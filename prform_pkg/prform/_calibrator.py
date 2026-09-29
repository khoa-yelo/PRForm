"""
PRFormCalibrator — five isotonic regressors mapping raw 3-class softmax to
calibrated per-nucleotide probabilities, plus a record-level isotonic.

Loaded from a dict-of-components joblib file, so the saved data is
independent of any specific module path.
"""

from importlib.resources import files

import joblib
import numpy as np
from scipy.ndimage import maximum_filter1d


class PRFormCalibrator:
    def __init__(self, iso_class0, iso_class1, iso_class2,
                 iso_minus1_flank, iso_plus1_flank, iso_seq, flank_k=3):
        self.iso_class0 = iso_class0
        self.iso_class1 = iso_class1
        self.iso_class2 = iso_class2
        self.iso_minus1_flank = iso_minus1_flank
        self.iso_plus1_flank = iso_plus1_flank
        self.iso_seq = iso_seq
        self.flank_k = int(flank_k)

    def predict(self, probs_3):
        """
        probs_3 : (3, L) raw softmax — rows = [no_PRF, dir-1, dir+1].

        Returns
        -------
        dict with
          probs_3            : (3, L) float32, sharp per-class calibrated, renormalized
          probs_minus1_flank : (L,)   float32, P(any true -1 site within +/- k)
          probs_plus1_flank  : (L,)   float32, P(any true +1 site within +/- k)
          sequence           : float, P(record contains any PRF site)
        """
        probs_3 = np.asarray(probs_3, dtype=np.float32)
        if probs_3.ndim != 2 or probs_3.shape[0] != 3:
            raise ValueError(f"probs_3 must be (3, L); got {probs_3.shape}")

        c0 = self.iso_class0.transform(probs_3[0])
        c1 = self.iso_class1.transform(probs_3[1])
        c2 = self.iso_class2.transform(probs_3[2])
        s = c0 + c1 + c2
        s = np.where(s == 0, 1.0, s)
        sharp = np.stack([c0 / s, c1 / s, c2 / s], axis=0).astype(np.float32)

        win = 2 * self.flank_k + 1
        w1 = maximum_filter1d(probs_3[1], size=win, mode="nearest")
        w2 = maximum_filter1d(probs_3[2], size=win, mode="nearest")
        flank_minus1 = self.iso_minus1_flank.transform(w1).astype(np.float32)
        flank_plus1 = self.iso_plus1_flank.transform(w2).astype(np.float32)

        prf_max = float((probs_3[1] + probs_3[2]).max())
        seq = float(self.iso_seq.transform([prf_max])[0])

        return {
            "probs_3": sharp,
            "probs_minus1_flank": flank_minus1,
            "probs_plus1_flank": flank_plus1,
            "sequence": seq,
        }

    def transform_sequence(self, prf_max):
        return float(self.iso_seq.transform([float(prf_max)])[0])


def load_components(fh):
    """Load a components dict from an open binary handle or a path."""
    return joblib.load(fh)


def load_bundled_calibrator():
    """Load the calibrator for the default bundled model.

    Retained for backwards compatibility; PRFormPredictor selects the
    calibrator that matches the chosen model instead.
    """
    path = files("prform._data").joinpath("calibrator_components.joblib")
    with path.open("rb") as fh:
        return PRFormCalibrator(**load_components(fh))
