from types import SimpleNamespace

from prform_web.annotations import _orf_payload


def test_orf_payload_separates_plus_strand_coding_and_stop_spans():
    orf = SimpleNamespace(start=0, end=12, strand="+", frame=1, aa_seq="MKT")

    payload = _orf_payload(orf)

    assert payload["start"] == 1
    assert payload["end"] == 12
    assert payload["coding_start"] == 1
    assert payload["coding_end"] == 9
    assert payload["stop_start"] == 10
    assert payload["stop_end"] == 12


def test_orf_payload_separates_minus_strand_coding_and_stop_spans():
    orf = SimpleNamespace(start=0, end=12, strand="-", frame=3, aa_seq="MKT")

    payload = _orf_payload(orf)

    assert payload["start"] == 1
    assert payload["end"] == 12
    assert payload["coding_start"] == 4
    assert payload["coding_end"] == 12
    assert payload["stop_start"] == 1
    assert payload["stop_end"] == 3
