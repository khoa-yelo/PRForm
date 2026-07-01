"""
PRFormPredictor — high-level interface around the bundled model + calibrator.

Loads the trained PRForm_10k checkpoint and the PRFormCalibrator, runs
inference in batches over FASTA-derived blocks, applies per-block
calibration (matching how the calibrator was fit), aggregates per-record
profiles, and returns a clean list of result dicts.
"""

from collections import defaultdict
from importlib.resources import files

import numpy as np
import torch

from prform._calibrator import PRFormCalibrator, load_bundled_calibrator
from prform._io import parse_fasta, sequence_to_blocks
from prform._model import PRForm_10k


_DEFAULT_BLOCK_LEN = 15000
_DEFAULT_FLANK = 5000
_TYPE_LABEL = {0: 0, 1: -1, 2: 1}
_TOP_PEAK_MIN_DISTANCE = 30


def _load_bundled_checkpoint(device):
    """Load the bundled PRForm_10k weights."""
    model = PRForm_10k(in_channels=4, mid_channels=32, out_channels=3, dropout=0.0)
    path = files("prform._data").joinpath("model_best.pth")
    with path.open("rb") as fh:
        state = torch.load(fh, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def _to_device(device):
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _find_top_k(prf_prob, type_arr, k, min_distance=_TOP_PEAK_MIN_DISTANCE):
    """Return separated PRF probability peaks, not adjacent bases in one bump."""
    if k <= 0:
        return []

    scores = np.asarray(prf_prob)
    valid_idx = np.flatnonzero(np.isfinite(scores))
    if valid_idx.size == 0:
        return [{"pos": -1, "prob": float("nan"), "type": 0}] * k

    min_distance = max(0, int(min_distance))
    ordered_idx = valid_idx[np.argsort(scores[valid_idx])[::-1]]
    top_idx = []
    for idx in ordered_idx:
        if all(abs(int(idx) - int(selected)) >= min_distance for selected in top_idx):
            top_idx.append(idx)
            if len(top_idx) >= k:
                break

    out = [
        {"pos": int(i) + 1,
         "prob": float(scores[i]),
         "type": int(type_arr[i])}
        for i in top_idx
    ]
    while len(out) < k:
        out.append({"pos": -1, "prob": float("nan"), "type": 0})
    return out


class PRFormPredictor:
    """
    Parameters
    ----------
    checkpoint : str or None
        Path to a PRForm checkpoint. None uses the bundled model.
    calibrator : PRFormCalibrator, str, or None
        Calibrator object, path to a components-dict joblib, or None for
        the bundled calibrator.
    device : str or torch.device, optional
        "cuda", "cpu", or torch.device(). Auto-detect if None.
    block_len, flank : int
        Override only if you trained a custom checkpoint with different
        block geometry. Defaults match the bundled model.
    batch_size : int
    """

    def __init__(self, checkpoint=None, calibrator=None, device=None,
                 block_len=_DEFAULT_BLOCK_LEN, flank=_DEFAULT_FLANK,
                 batch_size=36):
        self.device = _to_device(device)
        self.block_len = int(block_len)
        self.flank = int(flank)
        self.batch_size = int(batch_size)

        if checkpoint is None:
            self.model = _load_bundled_checkpoint(self.device)
        else:
            self.model = PRForm_10k(in_channels=4, mid_channels=32,
                                     out_channels=3, dropout=0.0)
            state = torch.load(checkpoint, map_location=self.device,
                               weights_only=True)
            self.model.load_state_dict(state)
            self.model.to(self.device).eval()

        if calibrator is None:
            self.calibrator = load_bundled_calibrator()
        elif isinstance(calibrator, PRFormCalibrator):
            self.calibrator = calibrator
        else:
            import joblib
            components = joblib.load(calibrator)
            self.calibrator = PRFormCalibrator(**components)

    @torch.no_grad()
    def _infer_blocks(self, blocks):
        """Run the model on a list of block dicts; return parallel arrays."""
        N = len(blocks)
        block_len = self.block_len
        # Pre-allocate the output (3, block_len) per block.
        probs_3 = np.empty((N, 3, block_len), dtype=np.float32)
        for start in range(0, N, self.batch_size):
            end = min(N, start + self.batch_size)
            batch = np.stack([b["x"] for b in blocks[start:end]], axis=0)
            x = torch.from_numpy(batch).float().permute(0, 2, 1).to(self.device)
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            probs_3[start:end] = probs
        return probs_3

    def _aggregate_record(self, blocks, probs_3, top_k):
        """Concatenate per-record blocks (using valid_len), apply calibration."""
        groups = defaultdict(list)
        for i, b in enumerate(blocks):
            groups[b["record_id"]].append(i)

        records = []
        for rec_id, idx_list in groups.items():
            order = sorted(idx_list, key=lambda i: blocks[i]["block_idx"])
            raw_parts = []
            for i in order:
                b = blocks[i]
                raw_parts.append(probs_3[i, :, :b["valid_len"]])
            if not any(p.shape[1] for p in raw_parts):
                continue
            raw = np.concatenate(raw_parts, axis=1).astype(np.float32)

            cal_out = self.calibrator.predict(raw)
            cal = cal_out["probs_3"]
            fm1 = cal_out["probs_minus1_flank"]
            fp1 = cal_out["probs_plus1_flank"]

            raw_max = float((raw[1] + raw[2]).max())
            seq_prob = self.calibrator.transform_sequence(raw_max)

            prf_prob = cal[1] + cal[2]
            pred_cls = cal.argmax(axis=0)
            type_arr = np.array([_TYPE_LABEL[int(c)] for c in pred_cls],
                                 dtype=np.int8)
            top = _find_top_k(prf_prob, type_arr, k=top_k)
            for t in top:
                if 0 < t["pos"] <= fm1.size:
                    t["flank_minus1"] = float(fm1[t["pos"] - 1])
                    t["flank_plus1"] = float(fp1[t["pos"] - 1])
                else:
                    t["flank_minus1"] = float("nan")
                    t["flank_plus1"] = float("nan")

            records.append({
                "accession_id": rec_id,
                "length": int(raw.shape[1]),
                "cal_probs_3": cal,
                "flank_minus1": fm1,
                "flank_plus1": fp1,
                "sequence_prob": float(seq_prob),
                "top": top,
            })
        return records

    def predict_sequences(self, sequences, top_k=3):
        """
        Parameters
        ----------
        sequences : iterable of (record_id, sequence_str)
        top_k : int

        Returns
        -------
        list of dicts (one per record)
        """
        blocks = []
        for rec_id, seq in sequences:
            blocks.extend(sequence_to_blocks(
                rec_id, seq, block_len=self.block_len, flank=self.flank,
            ))
        if not blocks:
            return []
        probs_3 = self._infer_blocks(blocks)
        return self._aggregate_record(blocks, probs_3, top_k)

    def predict_fasta(self, path, top_k=3):
        return self.predict_sequences(parse_fasta(path), top_k=top_k)
