import pytest

from app.answer.citations import cited_source_numbers


def test_no_citations_gives_empty_list() -> None:
    assert cited_source_numbers("The papers don't say.", 5) == []


def test_single_citation() -> None:
    assert cited_source_numbers("Transformers use attention [1].", 3) == [1]


def test_order_of_first_appearance_is_kept() -> None:
    assert cited_source_numbers("First [2], then [1], then [3].", 3) == [2, 1, 3]


def test_each_number_appears_at_most_once() -> None:
    assert cited_source_numbers("[1] and again [1], plus [2][1].", 3) == [1, 2]


def test_adjacent_citations_are_both_found() -> None:
    assert cited_source_numbers("Both agree [1][3].", 3) == [1, 3]


def test_multi_digit_numbers() -> None:
    assert cited_source_numbers("See [12] and [3].", 20) == [12, 3]


def test_out_of_range_numbers_are_ignored() -> None:
    # The model cited sources that don't exist; drop them.
    assert cited_source_numbers("Real [2], invalid [9] and [0].", 3) == [2]


def test_non_citation_brackets_are_ignored() -> None:
    assert cited_source_numbers("An array like arr[0] or a note [see appendix].", 5) == []


def test_unclosed_bracket_is_not_a_citation() -> None:
    assert cited_source_numbers("Half a bracket [1 and done.", 3) == []


def test_zero_sources_means_nothing_can_be_cited() -> None:
    assert cited_source_numbers("Somehow [1].", 0) == []


def test_negative_source_count_is_rejected() -> None:
    with pytest.raises(ValueError):
        cited_source_numbers("[1]", -1)
