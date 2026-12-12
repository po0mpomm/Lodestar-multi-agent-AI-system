"""Unit and property tests for Reciprocal Rank Fusion and top-k selection."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from lodestar.retrieval.fusion import rrf_fuse, select_top_k


def test_rrf_hand_computed_and_tie_determinism() -> None:
    vec = ["c1", "c2", "c3"]
    bm25 = ["c2", "c4", "c1"]
    scores = rrf_fuse([vec, bm25], k=60)
    assert abs(scores["c1"] - (1 / 61 + 1 / 63)) < 1e-12
    assert abs(scores["c2"] - (1 / 62 + 1 / 61)) < 1e-12
    assert abs(scores["c3"] - (1 / 63)) < 1e-12
    assert abs(scores["c4"] - (1 / 62)) < 1e-12

    # Tie breaking should be deterministic by ascending ID
    ties = {"b": 0.5, "a": 0.5, "c": 0.9}
    top = select_top_k(ties, k=2)
    assert [cid for cid, _ in top] == ["c", "a"]


@given(
    list_a=st.lists(st.text(min_size=1, max_size=6), unique=True, max_size=20),
    list_b=st.lists(st.text(min_size=1, max_size=6), unique=True, max_size=20),
)
@settings(max_examples=40)
def test_rrf_properties(list_a: list[str], list_b: list[str]) -> None:
    scores = rrf_fuse([list_a, list_b], k=60)
    assert set(scores.keys()) == set(list_a) | set(list_b)
    top = select_top_k(scores, k=5)
    assert len(top) <= 5
    # Scores in top-k are monotonically non-increasing
    assert all(top[i][1] >= top[i + 1][1] for i in range(len(top) - 1))
