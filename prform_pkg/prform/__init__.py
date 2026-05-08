"""prform — predict programmed ribosomal frameshift (PRF) sites."""

from importlib.resources import files

from prform.predictor import PRFormPredictor


def examples_dir():
    """Path to the bundled example FASTA fixtures (positive/ and negative/)."""
    return files("prform") / "_data" / "examples"


__version__ = "0.1.4"
__all__ = ["PRFormPredictor", "examples_dir", "__version__"]
