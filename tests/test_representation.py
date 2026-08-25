import pytest

from gdpa1.representation import clean_sequence


def test_clean_sequence_normalizes_and_filters():
    assert clean_sequence(" acd-xBZ ") == "ACD"


def test_clean_sequence_rejects_empty():
    with pytest.raises(ValueError):
        clean_sequence("---XXBZ")
