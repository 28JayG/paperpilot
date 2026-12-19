from sqlalchemy.orm import Session

from app.retrieval.search import text_search
from tests.support import add_texts

TEXTS = {
    "attention": "Self-attention lets every token weigh every other token.",
    "attention-and-transformer": (
        "The Transformer replaces recurrence with attention mechanisms throughout."
    ),
    "bert": "We fine-tune BERT on the GLUE benchmark.",
    "plants": "Photosynthesis converts light into chemical energy in plants.",
}


def test_finds_chunks_containing_the_word(session: Session) -> None:
    ids = add_texts(session, TEXTS)
    assert text_search(session, "BERT", limit=10) == [ids["bert"]]


def test_matches_word_forms_not_just_exact_strings(session: Session) -> None:
    # "mechanism" (singular) finds "mechanisms": both are stemmed to the same root.
    ids = add_texts(session, TEXTS)
    assert text_search(session, "mechanism", limit=10) == [ids["attention-and-transformer"]]


def test_a_chunk_needs_only_one_of_the_words(session: Session) -> None:
    # A natural-language question must not require every word to appear.
    ids = add_texts(session, TEXTS)
    found = text_search(session, "What do papers say about attention?", limit=10)
    assert set(found) == {ids["attention"], ids["attention-and-transformer"]}


def test_more_matching_words_rank_higher(session: Session) -> None:
    ids = add_texts(session, TEXTS)
    found = text_search(session, "transformer attention mechanisms", limit=10)
    assert found == [ids["attention-and-transformer"], ids["attention"]]


def test_limit_keeps_only_the_best(session: Session) -> None:
    ids = add_texts(session, TEXTS)
    assert text_search(session, "transformer attention mechanisms", limit=1) == [
        ids["attention-and-transformer"]
    ]


def test_stop_words_alone_match_nothing(session: Session) -> None:
    add_texts(session, TEXTS)
    assert text_search(session, "the of and", limit=10) == []


def test_no_match_gives_no_results(session: Session) -> None:
    add_texts(session, TEXTS)
    assert text_search(session, "kubernetes", limit=10) == []


def test_punctuation_and_operators_in_user_text_do_not_break_the_query(session: Session) -> None:
    ids = add_texts(session, TEXTS)
    assert text_search(session, "C++ & (BERT | !glue", limit=10) == [ids["bert"]]
