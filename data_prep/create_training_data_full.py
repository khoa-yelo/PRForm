"""
Create a single "full dataset" split from training_data_template_v2.csv for
the final production training run (after kfold evaluation has established
generalization).

Holds out a small random fraction (default 5%) of rows as `val` purely for
convergence monitoring; the rest goes to `train`. There is no test set.

Output: <outdir>/training_data.csv  (with a populated `split` column)
"""

import argparse
import os
import numpy as np
import pandas as pd


INPUT_PATH = "/projects/m000151/khoa/repos/PRForm/training_data/training_data_template_v2.csv"
DEFAULT_OUTDIR = "/scratch/m000151/khoa/training_data/full"
SEED = 42


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=INPUT_PATH,
                   help="Input CSV to split (default: the v2 template).")
    p.add_argument("--outdir", default=DEFAULT_OUTDIR)
    p.add_argument("--val_frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=SEED)
    return p.parse_args()


def main():
    args = parse_args()
    rng = np.random.RandomState(args.seed)

    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} rows  •  "
          f"{df['species_taxid'].nunique()} species  •  "
          f"{df['genus_merged'].nunique()} genera")

    n = len(df)
    n_val = int(round(n * args.val_frac))
    idx = np.arange(n)
    rng.shuffle(idx)
    val_idx = set(idx[:n_val].tolist())

    df = df.copy()
    df["split"] = np.where(np.isin(np.arange(n), list(val_idx)), "val", "train")

    counts = df["split"].value_counts()
    labeled = df[df["prf_type"].isin([-1.0, 1.0])]["split"].value_counts()
    print(f"All:     train={counts.get('train',0):>6}  val={counts.get('val',0):>5}")
    print(f"Labeled: train={labeled.get('train',0):>6}  val={labeled.get('val',0):>5}")

    os.makedirs(args.outdir, exist_ok=True)
    out_path = os.path.join(args.outdir, "training_data.csv")
    df.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
