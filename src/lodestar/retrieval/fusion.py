"""Reciprocal Rank Fusion and top-k selection."""

from __future__ import annotations

import heapq


def rrf_fuse(rankings: list[list[str]], *, k: int = 60) -> dict[str, float]:
    """Fuse ranked id lists: score(id) = sum over lists of 1 / (k + rank). Linear time."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


def select_top_k(scores: dict[str, float], k: int) -> list[tuple[str, float]]:
    """Best `k` entries by score, ties broken by ascending id. O(m log k)."""
    if k <= 0:
        return []
    return heapq.nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))
