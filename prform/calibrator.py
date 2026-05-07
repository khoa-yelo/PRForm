"""
PRForm calibration model.

Maps raw 3-class softmax probabilities from a trained PRForm checkpoint
to calibrated per-nucleotide and per-sequence probabilities.

Five fitted IsotonicRegression objects:
  - iso_class0/1/2     : sharp per-class calibrators
                          score = probs_3[c, p]
                          label = (target_cls[p] == c)
  - iso_minus1_flank   : flank-tolerant -1 PRF calibrator
                          score = max(probs_3[1, p-k : p+k+1])
                          label = any class-1 site within +/- k of p
  - iso_plus1_flank    : flank-tolerant +1 PRF calibrator (analogous)
  - iso_seq            : record-level
                          score = max over record of probs_3[1] + probs_3[2]
                          label = record contains any PRF site

Saved/loaded with joblib. Fit with prform/calibrate.py.
"""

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

    def __repr__(self):
        return f"PRFormCalibrator(flank_k={self.flank_k})"

    def predict(self, probs_3):
        """
        probs_3 : array (3, L) raw softmax — rows = [no_PRF, dir-1, dir+1].

        Returns
        -------
        dict with
          probs_3            : (3, L) float32, sharp per-class calibrated,
                                renormalized so each column sums to 1
          probs_minus1_flank : (L,)   float32, P(any true -1 site within +/- k)
          probs_plus1_flank  : (L,)   float32, P(any true +1 site within +/- k)
          sequence           : float, P(record contains any PRF)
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

    def transform_sharp(self, probs_3):
        """(3, L) raw -> (3, L) sharp calibrated (renormalized). No flank/sequence."""
        out = self.predict(probs_3)
        return out["probs_3"]

    def transform_flank(self, probs_3):
        """(3, L) raw -> (probs_minus1_flank, probs_plus1_flank)."""
        out = self.predict(probs_3)
        return out["probs_minus1_flank"], out["probs_plus1_flank"]

    def transform_sequence(self, prf_max):
        """Scalar max(p(-1)+p(+1)) over a record -> calibrated sequence prob."""
        return float(self.iso_seq.transform([float(prf_max)])[0])

    def save(self, path):
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"{path} is not a PRFormCalibrator (got {type(obj)})")
        return obj
