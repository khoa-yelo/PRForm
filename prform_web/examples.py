from __future__ import annotations

import os
from importlib.resources import files
from pathlib import Path

from .fasta import read_upload_bytes


WEB_EXAMPLES = {
    "influenza-genome": {
        "label": "Influenza A — full genome",
        "expected": "Full genome (all segments)",
        "archive": "GCF_000865725.1_ViralMultiSegProj15521_genomic.fna.gz",
    },
    "sars-cov2": {
        "label": "SARS-CoV-2",
        "expected": "Full genome",
        "archive": "GCF_009858895.2_ASM985889v3_genomic.fna.gz",
    },
    "nanovirus-no-prf": {
        "label": "Nanovirus (no PRF)",
        "expected": "Expected no PRF call",
        "path": "no_PRF/nanovirus.fasta",
    },
}


def load_web_example(example_id: str) -> tuple[dict[str, str], str] | None:
    """Load an allowlisted web_test archive or the packaged Nanovirus example."""
    example = WEB_EXAMPLES.get(example_id)
    if example is None:
        return None

    try:
        if "archive" in example:
            directory = Path(os.getenv("WEB_TEST_DIR", Path(__file__).resolve().parents[2] / "web_test"))
            path = directory / example["archive"]
            fasta_text = read_upload_bytes(path.name, path.read_bytes(), 20 * 1024 * 1024)
        else:
            path = files("prform._data").joinpath("examples", *example["path"].split("/"))
            fasta_text = path.read_text(encoding="utf-8")
    except (ModuleNotFoundError, OSError, TypeError, ValueError):
        return None
    return example, fasta_text
