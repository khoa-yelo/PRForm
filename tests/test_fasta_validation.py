from __future__ import annotations

import unittest

from prform_web.fasta import parse_fasta_text, validate_records


class FastaValidationTests(unittest.TestCase):
    def test_accepts_ambiguous_iupac_bases(self):
        records = parse_fasta_text(">seq1\nACGTUNRYSWKMBDHV\n")
        validate_records(records, max_records=20, max_record_bases=500_000, max_total_bases=2_000_000)
        self.assertEqual(records[0].accession_id, "seq1")
        self.assertEqual(records[0].length, 16)

    def test_rejects_bad_character_with_position(self):
        records = parse_fasta_text(">seq1\nACGTZ\n")
        with self.assertRaisesRegex(ValueError, "position 5"):
            validate_records(records, max_records=20, max_record_bases=500_000, max_total_bases=2_000_000)

    def test_rejects_unsafe_accession_id(self):
        records = parse_fasta_text(">bad/id\nACGT\n")
        with self.assertRaisesRegex(ValueError, "URL-safe"):
            validate_records(records, max_records=20, max_record_bases=500_000, max_total_bases=2_000_000)

    def test_rejects_record_size_limit(self):
        records = parse_fasta_text(">seq1\n" + ("A" * 11))
        with self.assertRaisesRegex(ValueError, "per-record limit"):
            validate_records(records, max_records=20, max_record_bases=10, max_total_bases=2_000_000)


if __name__ == "__main__":
    unittest.main()

