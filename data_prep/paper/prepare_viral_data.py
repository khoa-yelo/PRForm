from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO_ROOT / "data" / "viral_data_all"


def ensure_ncbi_dataset_root(root_dir: Path) -> Path:
    ncbi_dataset_dir = root_dir / "ncbi_dataset"
    if ncbi_dataset_dir.exists():
        return ncbi_dataset_dir

    legacy_data_dir = root_dir / "data"
    if legacy_data_dir.exists():
        ncbi_dataset_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(legacy_data_dir), str(ncbi_dataset_dir / "data"))
        return ncbi_dataset_dir

    raise FileNotFoundError(
        f"Could not find {ncbi_dataset_dir} or a legacy {legacy_data_dir} directory."
    )


def ensure_data_subset(
    ncbi_dataset_dir: Path,
    subset_mode: str = "symlink",
) -> Path:
    data_dir = ncbi_dataset_dir / "data"
    subset_dir = ncbi_dataset_dir / "data_subset"

    if not data_dir.exists():
        raise FileNotFoundError(f"Missing data directory: {data_dir}")

    if subset_dir.is_symlink() or subset_dir.exists():
        return subset_dir

    if subset_mode == "symlink":
        target = Path(os.path.relpath(data_dir, start=subset_dir.parent))
        subset_dir.symlink_to(target, target_is_directory=True)
        return subset_dir

    if subset_mode == "copy":
        shutil.copytree(data_dir, subset_dir)
        return subset_dir

    raise ValueError(f"Unsupported subset mode: {subset_mode}")


def summarize_layout(ncbi_dataset_dir: Path) -> None:
    data_dir = ncbi_dataset_dir / "data"
    subset_dir = ncbi_dataset_dir / "data_subset"
    print(f"ncbi_dataset: {ncbi_dataset_dir}")
    print(f"data:        {data_dir}")
    print(f"data_subset: {subset_dir}")
    if subset_dir.is_symlink():
        print(f"data_subset points to: {subset_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize the rehydrated NCBI Datasets folder into the layout used by this repo."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Root directory that should contain ncbi_dataset/ (default: data/viral_data_all)",
    )
    parser.add_argument(
        "--subset-mode",
        choices=["symlink", "copy"],
        default="symlink",
        help="How to create ncbi_dataset/data_subset when it does not already exist.",
    )
    args = parser.parse_args()

    ncbi_dataset_dir = ensure_ncbi_dataset_root(args.root.resolve())
    ensure_data_subset(ncbi_dataset_dir, subset_mode=args.subset_mode)
    summarize_layout(ncbi_dataset_dir)


if __name__ == "__main__":
    main()
