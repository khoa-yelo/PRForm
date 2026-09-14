from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
import contextlib
import io
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from prform_web.annotations import run_prokka_annotation


class AnnotationErrorReportingTests(unittest.TestCase):
    def test_failed_wrapper_does_not_retry_or_delete_original_diagnostics(self):
        wrapper = runpy.run_path(str(Path(__file__).resolve().parents[1] / "annotations" / "virus_annotate.py"))
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_dir = root / "annotation"
            output_dir.mkdir()
            original_log = output_dir / "prokka.log"
            original_log.write_text("synthetic original failure\n", encoding="utf-8")
            args = SimpleNamespace(
                input=str(root / "unused-input"), output=str(output_dir), prokka_executable="mock-prokka",
                force=False, prefix="synthetic", threads=1, metagenome=False,
                prokka_dbdir=None, noanno=False, strict_annotation=False,
            )
            with (
                patch.object(Path, "is_file", return_value=True),
                patch("subprocess.run", return_value=subprocess.CompletedProcess([], 7)) as runner,
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(SystemExit, "code 7"),
            ):
                wrapper["run_prokka"](args)
            runner.assert_called_once()
            self.assertNotIn("--noanno", runner.call_args.args[0])
            self.assertEqual(original_log.read_text(encoding="utf-8"), "synthetic original failure\n")

    def test_explicit_cli_noanno_option_remains_an_explicit_single_attempt(self):
        wrapper = runpy.run_path(str(Path(__file__).resolve().parents[1] / "annotations" / "virus_annotate.py"))
        args = SimpleNamespace(
            input="unused-input", output="unused-output", prokka_executable="mock-prokka",
            force=False, prefix="synthetic", threads=1, metagenome=False,
            prokka_dbdir=None, noanno=True, strict_annotation=False,
        )
        with (
            patch.object(Path, "is_file", return_value=True),
            patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as runner,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            wrapper["run_prokka"](args)
        runner.assert_called_once()
        self.assertIn("--noanno", runner.call_args.args[0])

    def test_failed_process_removing_output_directory_preserves_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_dir = root / "annotation"
            stderr = "Can't locate XML/Simple.pm in @INC\n"

            def failed_process(command, **kwargs):
                self.assertTrue(output_dir.is_dir())
                shutil.rmtree(output_dir)
                return subprocess.CompletedProcess(command, 1, stdout="starting\n", stderr=stderr)

            with (
                patch("prform_web.annotations.shutil.which", return_value="/mock/prokka"),
                patch("prform_web.annotations.subprocess.run", side_effect=failed_process),
            ):
                result = run_prokka_annotation(root / "unused-input.fasta", output_dir, threads=1)

            self.assertIsNone(result)
            self.assertEqual(
                (output_dir / "prokka_error.txt").read_text(encoding="utf-8"),
                "starting\n\n" + stderr,
            )
            self.assertIn(stderr, (output_dir / "prokka_output.txt").read_text(encoding="utf-8"))

    def test_missing_executable_launch_and_missing_artifact_preserve_explanations(self):
        cases = (
            (None, None, "not found on PATH"),
            ("/mock/prokka", OSError("synthetic launch failure"), "synthetic launch failure"),
            ("/mock/prokka", subprocess.CompletedProcess([], 0, stdout="synthetic stdout", stderr=""), "did not create prokka.gff"),
        )
        for executable, outcome, expected in cases:
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as tmp:
                output_dir = Path(tmp) / "annotation"
                with (
                    patch("prform_web.annotations.shutil.which", return_value=executable),
                    patch("prform_web.annotations.subprocess.run") as runner,
                ):
                    if isinstance(outcome, Exception):
                        runner.side_effect = outcome
                    else:
                        runner.return_value = outcome
                    self.assertIsNone(run_prokka_annotation(Path(tmp) / "unused-input", output_dir, threads=1))
                self.assertIn(expected, (output_dir / "prokka_error.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
