"""Check the container's process pipeline using ordinary text, never sequences."""
from __future__ import annotations

import shutil
import subprocess


def check_parallel_pipe() -> None:
    for executable in ("ps", "parallel", "cat"):
        if shutil.which(executable) is None:
            raise RuntimeError(f"Required runtime executable is missing: {executable}")
    sample = (
        ">dummy-one\nThis is ordinary test text, not sequence data.\n"
        ">dummy-two\nAnother sentence for a pipe test.\n"
    )
    result = subprocess.run(
        ["parallel", "--gnu", "--plain", "-j", "2", "--block", "64", "--recstart", ">", "--pipe", "cat"],
        input=sample, capture_output=True, text=True, timeout=20, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"GNU Parallel pipe failed (exit {result.returncode}): {result.stderr.strip()}")
    if sorted(result.stdout.splitlines()) != sorted(sample.splitlines()):
        raise RuntimeError("GNU Parallel pipe did not preserve the dummy text.")


if __name__ == "__main__":
    check_parallel_pipe()
    print("GNU Parallel runtime check passed using ordinary dummy text.")
