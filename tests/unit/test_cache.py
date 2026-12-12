"""Unit tests for the O(1) LRU cache."""

from __future__ import annotations

from lodestar.retrieval.cache import LRUCache


def test_lru_eviction_and_recency() -> None:
    cache: LRUCache[str, int] = LRUCache(capacity=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # "a" becomes MRU; "b" is LRU
    cache.put("c", 3)  # evicts "b"
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3
    assert len(cache) == 2


def test_lru_zero_capacity_disables_caching() -> None:
    cache: LRUCache[str, int] = LRUCache(capacity=0)
    cache.put("a", 1)
    assert cache.get("a") is None
    assert len(cache) == 0
