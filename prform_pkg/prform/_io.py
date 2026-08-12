"""
FASTA parsing + block construction for the bundled model.

Mirrors the blocking logic in the training repo so the bundled model sees
the same input layout it was trained on: each block is a (block_len + 2*flank,
4) one-hot tensor; ambiguous bases are all-zero.
"""

import os

import numpy as np


_NT_MAP = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3,
           "a": 0, "c": 1, "g": 2, "t": 3, "u": 3}

# IUPAC complements. Unrecognised characters pass through untranslated;
# one_hot() encodes them as all-zero rows either way, which is the same
# treatment they get on the forward strand.
_COMPLEMENT = str.maketrans(
    "ACGTUacgtuRYSWKMBDHVNryswkmbdhvn",
    "TGCAAtgcaaYRSWMKVHDBNyrswmkvhdbn",
)


def parse_fasta(path):
    """Yield (record_id, sequence) pairs from a FASTA file. Forward strand."""
    seq_id = None
    parts = []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip()
            if not line:
                continue
            if line.startswith(">"):
                if seq_id is not None:
                    yield seq_id, "".join(parts)
                seq_id = line[1:].split()[0]
                parts = []
            else:
                parts.append(line)
    if seq_id is not None:
        yield seq_id, "".join(parts)


def reverse_complement(seq):
    """Reverse complement of a DNA/RNA sequence (U complements to A)."""
    return seq.translate(_COMPLEMENT)[::-1]


def one_hot(seq):
    """A=0, C=1, G=2, T/U=3. Ambiguous bases get all-zero rows."""
    L = len(seq)
    oh = np.zeros((L, 4), dtype=np.uint8)
    for i, base in enumerate(seq):
        idx = _NT_MAP.get(base)
        if idx is not None:
            oh[i, idx] = 1
    return oh


def sequence_to_blocks(seq_id, sequence, block_len, flank):
    """
    Convert one sequence into a list of dict blocks. Each block carries the
    one-hot input window (channels-last (window, 4) for now) plus its
    block_idx and a valid-length count so right-padding can be stripped
    from the model output later.
    """
    raw = sequence.strip()
    oh = one_hot(raw)
    L = oh.shape[0]
    pad = (-L) % block_len
    if pad:
        oh = np.pad(oh, ((0, pad), (0, 0)), constant_values=0)
    oh = np.pad(oh, ((flank, flank), (0, 0)), constant_values=0)
    total = oh.shape[0]
    window = block_len + 2 * flank

    blocks = []
    idx = 0
    blk_idx = 0
    while idx + window <= total:
        block = oh[idx:idx + window]
        # Real (non-padded) positions in this block's CORE region.
        core_start = blk_idx * block_len
        core_end_real = min(L, core_start + block_len)
        valid_len = max(0, core_end_real - core_start)

        blocks.append({
            "record_id": seq_id,
            "block_idx": blk_idx,
            "valid_len": valid_len,
            "x": block,                # (window, 4) uint8
        })
        idx += block_len
        blk_idx += 1
    return blocks
