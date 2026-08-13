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
from prform._io import parse_fasta, reverse_complement, sequence_to_blocks
from prform._model import PRForm_10k


_DEFAULT_BLOCK_LEN = 15000
_DEFAULT_FLANK = 5000
_TYPE_LABEL = {0: 0, 1: -1, 2: 1}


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


def _find_top_k(prf_prob, type_arr, k):
    n = min(k, prf_prob.size)
    if n == 0:
        return [{"pos": -1, "prob": float("nan"), "type": 0}] * k
    top_idx = np.argsort(prf_prob)[-n:][::-1]
    out = [
        {"pos": int(i) + 1,
         "prob": float(prf_prob[i]),
         "type": int(type_arr[i])}
        for i in top_idx
    ]
    while len(out) < k:
        out.append({"pos": -1, "prob": float("nan"), "type": 0})
    return out


def _compute_peaks(cal, top_k):
    """Top-k calibrated PRF peaks from the per-nucleotide tracks."""
    prf_prob = cal[1] + cal[2]
    pred_cls = cal.argmax(axis=0)
    type_arr = np.array([_TYPE_LABEL[int(c)] for c in pred_cls], dtype=np.int8)
    return _find_top_k(prf_prob, type_arr, k=top_k)


def _flip_to_forward(rec, top_k):
    """Mirror a minus-strand record's per-nt tracks back into forward-genome
    coordinate order, so positions align with the orientation of the input
    FASTA. Class channels are unchanged (a -1 PRF read on the reverse
    complement is still a -1 PRF); only position order is reversed, so peaks
    are recomputed afterwards."""
    rec["cal_probs_3"] = rec["cal_probs_3"][:, ::-1].copy()
    rec["top"] = _compute_peaks(rec["cal_probs_3"], top_k)
    return rec


# _seq_prob is internal: it selects the winning strand, then is dropped before
# the records are returned.
_STRAND_VIEW_KEYS = ("_seq_prob", "cal_probs_3", "top")


def _strand_view(rec):
    """The per-strand payload kept alongside the merged record."""
    if rec is None:
        return None
    return {k: rec[k] for k in _STRAND_VIEW_KEYS}


def _merge_strands(fwd_records, rev_records, top_k):
    """Per record, keep the higher-scoring strand as the record's own values,
    and attach both orientations under "fwd"/"rev". The reverse pass is always
    flipped back to forward-genome coordinates, so both views index the input
    sequence identically. Adds the strand field."""
    rev_by_id = {r["accession_id"]: r for r in rev_records}
    out = []
    for f in fwd_records:
        r = rev_by_id.pop(f["accession_id"], None)
        if r is not None:
            r = _flip_to_forward(r, top_k)
        rev_wins = r is not None and r["_seq_prob"] > f["_seq_prob"]
        merged = dict(r if rev_wins else f)
        merged["strand"] = "-" if rev_wins else "+"
        merged["fwd"] = _strand_view(f)
        merged["rev"] = _strand_view(r)
        out.append(merged)
    # Defensive: records that only survived the reverse pass.
    for r in rev_by_id.values():
        r = _flip_to_forward(r, top_k)
        merged = dict(r)
        merged["strand"] = "-"
        merged["fwd"] = None
        merged["rev"] = _strand_view(r)
        out.append(merged)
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

            cal = self.calibrator.predict(raw)["probs_3"]

            raw_max = float((raw[1] + raw[2]).max())
            seq_prob = self.calibrator.transform_sequence(raw_max)

            records.append({
                "accession_id": rec_id,
                "length": int(raw.shape[1]),
                "cal_probs_3": cal,
                "top": _compute_peaks(cal, top_k),
                # Internal: picks the winning strand, dropped before returning.
                "_seq_prob": float(seq_prob),
            })
        return records

    def _score_one_strand(self, sequences, top_k):
        blocks = []
        for rec_id, seq in sequences:
            blocks.extend(sequence_to_blocks(
                rec_id, seq, block_len=self.block_len, flank=self.flank,
            ))
        if not blocks:
            return []
        probs_3 = self._infer_blocks(blocks)
        return self._aggregate_record(blocks, probs_3, top_k)

    def predict_sequences(self, sequences, top_k=3, both_strands=False):
        """
        Parameters
        ----------
        sequences : iterable of (record_id, sequence_str)
        top_k : int
        both_strands : bool
            Score each record on the forward strand and on its reverse
            complement, keeping the higher-scoring strand per record. PRForm
            is a directional detector, so a PRF encoded on the minus strand of
            the input is only visible on the reverse-complement pass. Doubles
            inference cost.

        Returns
        -------
        list of dicts (one per record), each with "accession_id", "length",
        "strand", "cal_probs_3" (3, L) and a "top" list of peaks - the winning
        strand's. With both_strands, "fwd" and "rev" additionally hold each
        orientation's own cal_probs_3 / top, both in forward-genome
        coordinates; without it they are None.
        """
        sequences = list(sequences)
        fwd = self._score_one_strand(sequences, top_k)
        if not both_strands:
            for r in fwd:
                r["strand"] = "+"
                r["fwd"] = None
                r["rev"] = None
            records = fwd
        else:
            rev = self._score_one_strand(
                [(rec_id, reverse_complement(seq)) for rec_id, seq in sequences],
                top_k,
            )
            records = _merge_strands(fwd, rev, top_k)
        for r in records:
            r.pop("_seq_prob", None)
            for view in (r.get("fwd"), r.get("rev")):
                if view is not None:
                    view.pop("_seq_prob", None)
        return records

    def predict_fasta(self, path, top_k=3, both_strands=False):
        return self.predict_sequences(parse_fasta(path), top_k=top_k,
                                      both_strands=both_strands)
