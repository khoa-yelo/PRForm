from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prform_web.annotations import (
    _gff_annotation_counts,
    _write_short_sequence_prokka_launcher,
    run_prokka_annotation,
)


def _gff_text(*, has_cds: bool, include_gene: bool = True) -> str:
    feature_rows = []
    if has_cds:
        if include_gene:
            feature_rows.append("virus\tProkka\tgene\t1\t9\t.\t+\t.\tID=gene1")
        feature_rows.append("virus\tProdigal\tCDS\t1\t9\t.\t+\t0\tID=cds1")
    return "\n".join(
        [
            "##gff-version 3",
            *feature_rows,
            "##FASTA",
            ">virus",
            "ATGATGTAA",
            "",
        ]
    )


def _tool_path(name: str) -> str | None:
    return {
        "prokka": "/opt/conda/bin/prokka",
        "prodigal": "/opt/conda/bin/prodigal",
    }.get(name)


class ProkkaAnnotationTests(unittest.TestCase):
    def _run_with_generated_gffs(
        self,
        normal_has_cds: bool,
        fallback_has_cds: bool,
        compatibility_has_cds: bool = False,
    ):
        def fake_run(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
            is_direct_prodigal = command[0] == "/opt/conda/bin/prodigal"
            is_compatibility_retry = "--metagenome" in command
            gff_path = (
                Path(command[command.index("-o") + 1])
                if is_direct_prodigal
                else Path(command[command.index("-o") + 1]) / "prokka.gff"
            )
            if is_direct_prodigal:
                has_cds = fallback_has_cds
            elif is_compatibility_retry:
                has_cds = compatibility_has_cds
            else:
                has_cds = normal_has_cds
            gff_path.parent.mkdir(parents=True, exist_ok=True)
            gff_path.write_text(
                _gff_text(
                    has_cds=has_cds,
                    include_gene=not is_direct_prodigal,
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        return fake_run

    def test_normal_prokka_output_with_cds_is_kept_without_retry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            fasta_path = root / "input.fasta"
            output_dir = root / "prokka"
            fasta_path.write_text(">virus\nATGATGTAA\n", encoding="utf-8")

            with (
                patch("prform_web.annotations.shutil.which", side_effect=_tool_path),
                patch(
                    "prform_web.annotations.subprocess.run",
                    side_effect=self._run_with_generated_gffs(normal_has_cds=True, fallback_has_cds=True),
                ) as run,
            ):
                gff = run_prokka_annotation(fasta_path, output_dir, threads=2)

            self.assertEqual(gff, output_dir / "prokka.gff")
            self.assertEqual(run.call_count, 1)
            self.assertNotIn("--metagenome", run.call_args.args[0])

    def test_header_only_normal_gff_uses_direct_prodigal_metagenome_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            fasta_path = root / "input.fasta"
            output_dir = root / "prokka"
            fasta_path.write_text(">virus\nATGATGTAA\n", encoding="utf-8")

            with (
                patch("prform_web.annotations.shutil.which", side_effect=_tool_path),
                patch("prform_web.annotations._write_short_sequence_prokka_launcher", return_value=None),
                patch(
                    "prform_web.annotations.subprocess.run",
                    side_effect=self._run_with_generated_gffs(normal_has_cds=False, fallback_has_cds=True),
                ) as run,
            ):
                gff = run_prokka_annotation(fasta_path, output_dir, threads=2)

            self.assertEqual(gff, output_dir / "metagenome" / "prokka.gff")
            self.assertEqual(run.call_count, 2)
            self.assertNotIn("--metagenome", run.call_args_list[0].args[0])
            fallback_command = run.call_args_list[1].args[0]
            self.assertEqual(fallback_command[0], "/opt/conda/bin/prodigal")
            self.assertEqual(fallback_command[fallback_command.index("-p") + 1], "meta")
            self.assertEqual(Path(fallback_command[fallback_command.index("-o") + 1]), output_dir / "metagenome" / "prokka.gff")
            self.assertEqual(_gff_annotation_counts(gff), (1, 1))

    def test_header_only_normal_gff_uses_patched_short_sequence_prokka_before_prodigal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            fasta_path = root / "input.fasta"
            output_dir = root / "prokka"
            launcher = root / "prokka-short-sequence.pl"
            dbdir = root / "db"
            dbdir.mkdir()
            fasta_path.write_text(">virus\nATGATGTAA\n", encoding="utf-8")

            with (
                patch("prform_web.annotations.shutil.which", side_effect=_tool_path),
                patch("prform_web.annotations._write_short_sequence_prokka_launcher", return_value=launcher),
                patch("prform_web.annotations._prokka_database_dir", return_value=dbdir),
                patch(
                    "prform_web.annotations.subprocess.run",
                    side_effect=self._run_with_generated_gffs(
                        normal_has_cds=False,
                        fallback_has_cds=False,
                        compatibility_has_cds=True,
                    ),
                ) as run,
            ):
                gff = run_prokka_annotation(fasta_path, output_dir, threads=2)

            self.assertEqual(gff, output_dir / "metagenome-prokka" / "prokka.gff")
            self.assertEqual(run.call_count, 2)
            compatibility_command = run.call_args_list[1].args[0]
            self.assertIn("--metagenome", compatibility_command)
            self.assertIn("--strict-annotation", compatibility_command)
            self.assertIn("--prokka-executable", compatibility_command)
            self.assertEqual(
                compatibility_command[compatibility_command.index("--prokka-executable") + 1],
                str(launcher),
            )
            self.assertEqual(
                compatibility_command[compatibility_command.index("--prokka-dbdir") + 1],
                str(dbdir),
            )
            self.assertNotIn("/opt/conda/bin/prodigal", compatibility_command)

    def test_failed_short_sequence_prokka_compatibility_keeps_direct_prodigal_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            fasta_path = root / "input.fasta"
            output_dir = root / "prokka"
            launcher = root / "prokka-short-sequence.pl"
            dbdir = root / "db"
            dbdir.mkdir()
            fasta_path.write_text(">virus\nATGATGTAA\n", encoding="utf-8")

            with (
                patch("prform_web.annotations.shutil.which", side_effect=_tool_path),
                patch("prform_web.annotations._write_short_sequence_prokka_launcher", return_value=launcher),
                patch("prform_web.annotations._prokka_database_dir", return_value=dbdir),
                patch(
                    "prform_web.annotations.subprocess.run",
                    side_effect=self._run_with_generated_gffs(
                        normal_has_cds=False,
                        fallback_has_cds=True,
                        compatibility_has_cds=False,
                    ),
                ) as run,
            ):
                gff = run_prokka_annotation(fasta_path, output_dir, threads=2)

            self.assertEqual(gff, output_dir / "metagenome" / "prokka.gff")
            self.assertEqual(run.call_count, 3)
            self.assertIn("--metagenome", run.call_args_list[1].args[0])
            direct_prodigal_command = run.call_args_list[2].args[0]
            self.assertEqual(direct_prodigal_command[0], "/opt/conda/bin/prodigal")
            self.assertEqual(direct_prodigal_command[direct_prodigal_command.index("-p") + 1], "meta")
            self.assertTrue((output_dir / "metagenome-prokka" / "prokka_compat_error.txt").exists())

    def test_header_only_normal_and_metagenome_outputs_are_not_published(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            fasta_path = root / "input.fasta"
            output_dir = root / "prokka"
            fasta_path.write_text(">virus\nATGATGTAA\n", encoding="utf-8")

            with (
                patch("prform_web.annotations.shutil.which", side_effect=_tool_path),
                patch("prform_web.annotations._write_short_sequence_prokka_launcher", return_value=None),
                patch(
                    "prform_web.annotations.subprocess.run",
                    side_effect=self._run_with_generated_gffs(normal_has_cds=False, fallback_has_cds=False),
                ) as run,
            ):
                gff = run_prokka_annotation(fasta_path, output_dir, threads=2)

            self.assertIsNone(gff)
            self.assertEqual(run.call_count, 2)
            self.assertIn("without CDS features", (output_dir / "prokka_error.txt").read_text(encoding="utf-8"))

    def test_header_only_normal_gff_reports_missing_prodigal_without_retry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            fasta_path = root / "input.fasta"
            output_dir = root / "prokka"
            fasta_path.write_text(">virus\nATGATGTAA\n", encoding="utf-8")

            with (
                patch("prform_web.annotations.shutil.which", side_effect=lambda tool: _tool_path(tool) if tool == "prokka" else None),
                patch("prform_web.annotations._write_short_sequence_prokka_launcher", return_value=None),
                patch(
                    "prform_web.annotations.subprocess.run",
                    side_effect=self._run_with_generated_gffs(normal_has_cds=False, fallback_has_cds=False),
                ) as run,
            ):
                gff = run_prokka_annotation(fasta_path, output_dir, threads=2)

            self.assertIsNone(gff)
            self.assertEqual(run.call_count, 1)
            self.assertIn("prodigal was not found", (output_dir / "prokka_error.txt").read_text(encoding="utf-8"))

    def test_gff_rows_after_fasta_are_not_counted_as_annotation_features(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            gff_path = Path(temporary_directory) / "prokka.gff"
            gff_path.write_text(
                "##gff-version 3\n##FASTA\nvirus\tProkka\tCDS\t1\t9\t.\t+\t0\tID=cds1\n",
                encoding="utf-8",
            )

            self.assertEqual(_gff_annotation_counts(gff_path), (0, 0))

    def test_short_sequence_launcher_patches_only_the_known_prokka_fragments(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "prokka"
            output_dir = root / "output"
            source.write_text(
                "\n".join(
                    [
                        "#!/usr/bin/env perl",
                        "my $prodigal_mode = ($totalbp >= 100000 && !$metagenome) || defined $prodigaltf ? 'single' : 'meta';",
                        "    runcmd(",
                        "      \"cat \\Q$faa_name\\E | ${PARALLELCMD}$paropts --block $bsize --recstart '>' --pipe\". ",
                        "      \" $cmd > \\Q$bls_name\\E 2> /dev/null\" ",
                        "    );",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            source.chmod(0o755)

            launcher = _write_short_sequence_prokka_launcher(str(source), output_dir)

            self.assertIsNotNone(launcher)
            assert launcher is not None
            patched = launcher.read_text(encoding="utf-8")
            self.assertIn("|| $prodigaltf", patched)
            self.assertNotIn("|| defined $prodigaltf", patched)
            self.assertNotIn("${PARALLELCMD}$paropts", patched)
            self.assertIn(
                "cat \\Q$faa_name\\E | $cmd > \\Q$bls_name\\E 2> \\Q$outdir/$outname.stderr\\E",
                patched,
            )
            if os.name != "nt":
                self.assertTrue(launcher.stat().st_mode & 0o100)


if __name__ == "__main__":
    unittest.main()
