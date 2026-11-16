"""Synthetic translation/junction checks; no model or biological data is loaded."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from Bio import SeqIO
from Bio.Seq import Seq

from annotations.prf_products import Gene, generate_prf_products, parse_gff_genes
from prform_web.annotations import seed_prf_products


FIXTURE = json.loads((Path(__file__).parent / "fixtures/synthetic_frame_contract.json").read_text(encoding="utf-8"))


class FrameshiftContractTests(unittest.TestCase):
    def test_both_strands_and_phases_match_the_shared_frontend_expectations(self):
        for strand in ("+", "-"):
            for phase in (0, 1, 2):
                with self.subTest(strand=strand, phase=phase):
                    oriented = "A" * phase + FIXTURE["sequence"]
                    sequence = oriented if strand == "+" else str(Seq(oriented).reverse_complement())
                    site = phase + 9 if strand == "+" else len(sequence) - phase - 8
                    genes = [Gene("synthetic", 1, len(sequence), strand, phase=phase)]
                    products = {item[0]: item for item in generate_prf_products(sequence, genes, site)}
                    for shift, key in (("-1", "minus"), ("+1", "plus")):
                        self.assertEqual(products[shift][2], FIXTURE["upstream"])
                        self.assertEqual(products[shift][3], FIXTURE[key]["downstream"])
                        self.assertEqual(products[shift][4], FIXTURE["upstream"] + FIXTURE[key]["downstream"])

    def test_inside_codon_candidates_use_their_codon_end_and_keep_the_reported_site(self):
        for strand in ("+", "-"):
            for oriented_site in (7, 8, 9):
                sequence = FIXTURE["sequence"]
                site, junction = oriented_site, FIXTURE["boundary1"]
                if strand == "-":
                    sequence = str(Seq(sequence).reverse_complement())
                    site = len(sequence) - oriented_site + 1
                    junction = len(sequence) - FIXTURE["boundary1"] + 1
                with self.subTest(strand=strand, site=site):
                    products = {item[0]: item for item in generate_prf_products(sequence, [Gene("synthetic", 1, len(sequence), strand)], site)}
                    for shift, key in (("-1", "minus"), ("+1", "plus")):
                        self.assertEqual(products[shift][4], FIXTURE["upstream"] + FIXTURE[key]["downstream"])
                        self.assertEqual(products[shift][5]["prf_site"], site)
                        self.assertEqual(products[shift][5]["junction_site"], junction)

    def test_site_before_the_first_complete_codon_is_not_exported(self):
        sequence = "AA" + FIXTURE["sequence"]
        self.assertEqual(list(generate_prf_products(sequence, [Gene("synthetic", 1, len(sequence), "+", phase=2)], 2)), [])

    def test_gene_rows_are_used_only_where_no_cds_covers_the_site(self):
        sequence = FIXTURE["sequence"]
        gene_row = Gene("gene_row", 1, len(sequence), "+", feature_type="gene")
        cds_row = Gene("cds_row", 1, len(sequence), "+")
        both = list(generate_prf_products(sequence, [gene_row, cds_row], 9))
        self.assertEqual({item[1] for item in both}, {"cds_row"})
        gene_only = list(generate_prf_products(sequence, [gene_row], 9))
        self.assertEqual({item[1] for item in gene_only}, {"gene_row"})
        self.assertEqual([item[4] for item in gene_only], [item[4] for item in both])

    def test_upstream_stop_prevents_a_fabricated_fusion(self):
        self.assertEqual(list(generate_prf_products("ATGTAACAACAA", [Gene("synthetic", 1, 12, "+")], 9)), [])

    def test_unknown_phase_prevents_a_fabricated_fusion(self):
        self.assertEqual(list(generate_prf_products(FIXTURE["sequence"], [Gene("synthetic", 1, 33, "+", phase=None)], 9)), [])

    def test_gff_retains_phase_record_and_multipart_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.gff"
            path.write_text(
                "synthetic\tmock\tCDS\t1\t9\t.\t+\t1\tID=joined\n"
                "synthetic\tmock\tCDS\t13\t21\t.\t+\t0\tID=joined\n",
                encoding="utf-8",
            )
            genes = parse_gff_genes(str(path))
            self.assertEqual(genes[0].phase, 1)
            self.assertEqual(genes[0].seqid, "synthetic")
            self.assertTrue(all(gene.segment_count == 2 for gene in genes))
            # The first piece's phase 1 puts a stop in the joined frame, so no fusion is exported.
            self.assertEqual(list(generate_prf_products("ATGAAACCCTAAGGGTTTTAA", genes, 15)), [])

    def test_shared_display_name_does_not_merge_distinct_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.gff"
            path.write_text(
                "synthetic\tmock\tgene\t1\t33\t.\t+\t.\tName=shared;ID=gene\n"
                "synthetic\tmock\tCDS\t1\t33\t.\t+\t0\tName=shared;ID=cds\n",
                encoding="utf-8",
            )
            self.assertTrue(all(gene.segment_count == 1 for gene in parse_gff_genes(str(path))))

    def test_seed_export_uses_requested_record_and_its_gff_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fasta_path, gff_path = root / "synthetic.fasta", root / "synthetic.gff"
            sequence_b = "ATGTTT" + FIXTURE["sequence"][6:]
            fasta_path.write_text(
                f">synthetic_a\n{FIXTURE['sequence']}\n>synthetic_b\n{sequence_b}\n>synthetic_stop\nATGTAACAACAA\n",
                encoding="utf-8",
            )
            gff_path.write_text(
                "synthetic_a\tmock\tCDS\t1\t33\t.\t+\t0\tID=cds_a\n"
                "synthetic_b\tmock\tgene\t1\t33\t.\t+\t.\tID=gene_b\n"
                "synthetic_b\tmock\tCDS\t1\t33\t.\t+\t0\tID=cds_b\n"
                "synthetic_stop\tmock\tCDS\t1\t12\t.\t+\t0\tID=cds_stop\n", encoding="utf-8",
            )
            seed_prf_products(fasta_path, gff_path, root / "output", {"synthetic_b": [{"pos": 9, "type": -1}]}, {"synthetic_b": "+"})
            records = list(SeqIO.parse(root / "output/products/synthetic_b_9_products.faa", "fasta"))
            minus = next(record for record in records if record.id.endswith("_PRF-1"))
            self.assertEqual(str(minus.seq), "MFPRV")
            # One product per previewed shift: no gene-row duplicate, no +/-2.
            self.assertEqual([record.id for record in records], ["cds_b_PRF-1", "cds_b_PRF+1"])
            with (root / "output/products/synthetic_b_9_summary.tsv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            self.assertTrue(all(row["n_term_len_aa"] == "3" for row in rows))
            self.assertTrue(all(row["junction_site"] == "9" for row in rows))

            # Inside the same codon: the same protein, with the reported site kept.
            manifest = seed_prf_products(fasta_path, gff_path, root / "inside", {"synthetic_b": [{"pos": 8, "type": -1}]}, {"synthetic_b": "+"})
            entry = json.loads(manifest.read_text(encoding="utf-8"))["products"][0]
            self.assertEqual((entry["status"], entry["pos"]), ("ready", 8))
            self.assertEqual(entry["fasta"], "products/synthetic_b_8_products.faa")
            self.assertEqual(entry["summary"], "products/synthetic_b_8_summary.tsv")
            inside = list(SeqIO.parse(root / "inside" / entry["fasta"], "fasta"))
            self.assertEqual([str(record.seq) for record in inside], [str(record.seq) for record in records])
            self.assertIn("site=8 junction=9", inside[0].description)

            manifest = seed_prf_products(fasta_path, gff_path, root / "unresolved", {"synthetic_stop": [{"pos": 9, "type": -1}]}, {"synthetic_stop": "+"})
            entry = json.loads(manifest.read_text(encoding="utf-8"))["products"][0]
            self.assertFalse(entry["ok"])
            self.assertEqual(entry["status"], "unresolved")
            self.assertIsNone(entry["fasta"])
            self.assertEqual(list((root / "unresolved/products").iterdir()), [])


JOINED = json.loads((Path(__file__).parent / "fixtures/synthetic_joined_contract.json").read_text(encoding="utf-8"))


def _on_strand(case: dict, strand: str) -> tuple[str, str, int, int]:
    """Return sequence, GFF text, site and junction for a fixture case on one strand."""
    length = len(case["sequence"])
    mirror = lambda position: length - position + 1  # noqa: E731
    if strand == "+":
        sequence, pieces, site, junction = case["sequence"], case["pieces"], case["site"], case["junction"]
    else:
        sequence = str(Seq(case["sequence"]).reverse_complement())
        pieces = [[mirror(end), mirror(start), phase] for start, end, phase in case["pieces"]]
        site, junction = mirror(case["site"]), mirror(case["junction"])
    gff = "".join(
        f"synthetic\tmock\tCDS\t{start}\t{end}\t.\t{strand}\t{phase}\tID=split_gene\n" for start, end, phase in pieces
    )
    return sequence, gff, site, junction


class JoinedGeneExportTests(unittest.TestCase):
    def _products(self, sequence: str, gff: str, site: int) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.gff"
            path.write_text(gff, encoding="utf-8")
            genes = parse_gff_genes(str(path))
        return {item[0]: item for item in generate_prf_products(sequence, genes, site)}

    def test_genes_in_pieces_export_the_same_proteins_as_the_browser_on_both_strands(self):
        for case in JOINED["cases"]:
            for strand in ("+", "-"):
                with self.subTest(case=case["name"], strand=strand):
                    sequence, gff, site, junction = _on_strand(case, strand)
                    products = self._products(sequence, gff, site)
                    self.assertEqual(products["-1"][4], case["upstream"] + case["minus"])
                    self.assertEqual(products["+1"][4], case["upstream"] + case["plus"])
                    details = products["-1"][5]
                    self.assertEqual((details["prf_site"], details["junction_site"]), (site, junction))
                    if strand == "+":
                        starts = [start for start, _, _ in case["pieces"]]
                        ends = [end for _, end, _ in case["pieces"]]
                        self.assertEqual((details["gene_start"], details["gene_end"]), (min(starts), max(ends)))

    def test_a_one_piece_cds_covering_the_site_is_used_instead_of_joining(self):
        case = JOINED["cases"][1]
        sequence, gff, site, _ = _on_strand(case, "+")
        gff += f"synthetic\tmock\tCDS\t1\t{len(sequence)}\t.\t+\t0\tID=one_piece\n"
        products = list(generate_prf_products(sequence, parse_gff_genes_from_text(gff), site))
        self.assertEqual({item[1] for item in products}, {"one_piece"})


def parse_gff_genes_from_text(text: str):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "synthetic.gff"
        path.write_text(text, encoding="utf-8")
        return parse_gff_genes(str(path))


if __name__ == "__main__":
    unittest.main()
