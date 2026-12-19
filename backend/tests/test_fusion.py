import pytest

from app.retrieval.fusion import reciprocal_rank_fusion


def fuse(rankings: list[list[int]], k: int = 60) -> tuple[list[int], list[float]]:
    """Split the result into (ids, scores) so tests can compare scores approximately."""
    fused = reciprocal_rank_fusion(rankings, k=k)
    return [i for i, _ in fused], [s for _, s in fused]


def test_no_rankings_gives_nothing():
    assert reciprocal_rank_fusion([]) == []


def test_empty_rankings_give_nothing():
    assert reciprocal_rank_fusion([[], []]) == []


def test_single_ranking_keeps_its_order_and_scores_by_position():
    ids, scores = fuse([[10, 20, 30]])
    assert ids == [10, 20, 30]
    assert scores == pytest.approx([1 / 61, 1 / 62, 1 / 63])


def test_an_empty_ranking_adds_nothing():
    ids, scores = fuse([[], [5]])
    assert ids == [5]
    assert scores == pytest.approx([1 / 61])


def test_item_in_both_lists_beats_item_in_one():
    # id 1: 1/61 + 1/62, id 3: 1/63 + 1/61, id 2: 1/62 only
    ids, scores = fuse([[1, 2, 3], [3, 1]])
    assert ids == [1, 3, 2]
    assert scores == pytest.approx([1 / 61 + 1 / 62, 1 / 63 + 1 / 61, 1 / 62])


def test_agreement_beats_being_first_in_only_one_list():
    # id 2 is never first, but both lists like it: 1/62 + 1/62 > 1/61.
    ids, _ = fuse([[1, 2], [3, 2]])
    assert ids == [2, 1, 3]


def test_ties_keep_first_appearance_order():
    # 1 and 3 are both rank 1 somewhere, 2 and 4 both rank 2 somewhere.
    ids, _ = fuse([[1, 2], [3, 4]])
    assert ids == [1, 3, 2, 4]


def test_k_controls_how_steeply_scores_fall():
    _, scores = fuse([[7, 8]], k=0)
    assert scores == pytest.approx([1 / 1, 1 / 2])


def test_negative_k_is_rejected():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1, 2]], k=-1)
