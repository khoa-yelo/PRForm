"""
Create random K-fold splits from training_data_template_v2.csv for OOF scoring.

Two split modes are supported (selected via --split-by):

  species   — randomly split SPECIES into K groups (in-distribution generalization
              estimate; siblings of the same species are kept together so very
              near-duplicate sequences don't leak across train/test).
  sequence  — randomly split RECORDS (rows) into K groups (most permissive
              estimate; near-duplicates may co-occur on both sides — useful
              only as a memorization upper bound).

K=5 folds, fold rotation: train=60%, val=20%, test=20%.
  - groups are shuffled then divided into 5 chunks.
  - For fold k: test=group[k], val=group[(k+1)%5], train=remaining 3 groups.
  - For species split: rows with NaN species_taxid always go to train.

Output: one directory per fold under <outdir>/
  fold_0/training_data.csv ... fold_4/training_data.csv
"""

import argparse
import os
import pandas as pd
import numpy as np


INPUT_PATH = "/projects/m000151/khoa/repos/PRForm/training_data/training_data_template_v2.csv"
# Output to /scratch (602 TB free) since /projects only has ~150 GB free and
# each fold artifact is ~32 GB.
DEFAULT_OUTDIR = {
    "species":  "/scratch/m000151/khoa/training_data/species_random_kfold",
    "sequence": "/scratch/m000151/khoa/training_data/sequence_random_kfold",
}
K = 5
SEED = 42


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split-by", choices=["species", "sequence"], required=True)
    p.add_argument("--outdir", default=None,
                   help="Output directory (default: per-mode default under training_data/)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--k", type=int, default=K)
    return p.parse_args()


def main():
    args = parse_args()
    outdir = args.outdir or DEFAULT_OUTDIR[args.split_by]
    rng = np.random.RandomState(args.seed)

    df = pd.read_csv(INPUT_PATH)
    print(f"Loaded {len(df)} rows  •  "
          f"{df['species_taxid'].nunique()} species  •  "
          f"{df['genus_merged'].nunique()} genera")

    if args.split_by == "species":
        # group by species_taxid; NaN species → always train
        all_keys = df["species_taxid"].dropna().unique()
        keys = np.array(list(all_keys))
        rng.shuffle(keys)
        key_groups = np.array_split(keys, args.k)
        print(f"Species per fold group: {[len(g) for g in key_groups]}")

        labeled_keys = set(
            df.loc[df["prf_type"].isin([-1.0, 1.0]), "species_taxid"].dropna().unique()
        )
        for i, grp in enumerate(key_groups):
            n_lab = sum(1 for s in grp if s in labeled_keys)
            print(f"  Group {i}: {len(grp)} species, {n_lab} with labels")
    else:
        # sequence-level random split: shuffle row indices
        idx = np.arange(len(df))
        rng.shuffle(idx)
        key_groups = np.array_split(idx, args.k)
        print(f"Rows per fold group: {[len(g) for g in key_groups]}")

    os.makedirs(outdir, exist_ok=True)

    for fold_idx in range(args.k):
        if args.split_by == "species":
            test_keys  = set(key_groups[fold_idx])
            val_keys   = set(key_groups[(fold_idx + 1) % args.k])
            train_keys = set()
            for j in range(args.k):
                if j != fold_idx and j != (fold_idx + 1) % args.k:
                    train_keys.update(key_groups[j])

            split = np.where(
                df["species_taxid"].isna() | df["species_taxid"].isin(train_keys), "train",
                np.where(df["species_taxid"].isin(val_keys), "val", "test"),
            )
        else:
            test_idx  = set(key_groups[fold_idx].tolist())
            val_idx   = set(key_groups[(fold_idx + 1) % args.k].tolist())
            row_idx = np.arange(len(df))
            split = np.where(
                np.isin(row_idx, list(test_idx)), "test",
                np.where(np.isin(row_idx, list(val_idx)), "val", "train"),
            )

        df_fold = df.copy()
        df_fold["split"] = split

        counts = df_fold["split"].value_counts()
        labeled_counts = (
            df_fold[df_fold["prf_type"].isin([-1.0, 1.0])]["split"].value_counts()
        )
        print(f"\nFold {fold_idx}:")
        print(f"  All:     train={counts.get('train',0):>6}  "
              f"val={counts.get('val',0):>5}  test={counts.get('test',0):>5}")
        print(f"  Labeled: train={labeled_counts.get('train',0):>6}  "
              f"val={labeled_counts.get('val',0):>5}  test={labeled_counts.get('test',0):>5}")

        fold_dir = os.path.join(outdir, f"fold_{fold_idx}")
        os.makedirs(fold_dir, exist_ok=True)
        df_fold.to_csv(os.path.join(fold_dir, "training_data.csv"), index=False)

    print(f"\nDone. Wrote {args.k} folds to {outdir}  (split-by={args.split_by})")


if __name__ == "__main__":
    main()
