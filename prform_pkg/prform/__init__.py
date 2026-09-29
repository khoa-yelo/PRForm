"""prform — predict programmed ribosomal frameshift (PRF) sites."""

from importlib.resources import files

from prform.predictor import (
    DEFAULT_MODEL,
    MODEL_NAMES,
    PRFormPredictor,
    available_models,
)


def examples_dir():
    """Path to the bundled example FASTA fixtures (positive/ and negative/)."""
    return files("prform") / "_data" / "examples"


__version__ = "0.3.0"
__all__ = ["PRFormPredictor", "available_models", "examples_dir",
           "DEFAULT_MODEL", "MODEL_NAMES", "__version__"]
