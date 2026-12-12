"""Hybrid vector + BM25 retrieval fused with RRF and gated by a cosine threshold."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Literal, Self

import duckdb

from lodestar.config import Settings
from lodestar.errors import IndexEmptyError
from lodestar.retrieval.cache import LRUCache
from lodestar.retrieval.embedder import Embedder
from lodestar.retrieval.fusion import rrf_fuse, select_top_k
from lodestar.retrieval.store import (
    StoredChunkRow,
    bm25_candidates,
    count_chunks,
    fetch_chunks_with_cosine,
    open_connection,
    vector_candidates,
)
from lodestar.schemas import RetrievedChunk

SearchMode = Literal["hybrid", "vector", "bm25"]


@dataclass(frozen=True, slots=True)
class SearchResult:
    chunks: list[RetrievedChunk]
    latency_ms: int


class HybridRetriever:
    """Retrieval pipeline over a read-only DuckDB connection, with a query-embedding LRU."""

    def __init__(self, settings: Settings, embedder: Embedder) -> None:
        self._settings = settings
        self._embedder = embedder
        self._query_cache: LRUCache[str, list[float]] = LRUCache(settings.query_cache_size)
        self._in_session = False
        self._stack: ExitStack | None = None
        self._con: duckdb.DuckDBPyConnection | None = None
        self._con_lock = threading.RLock()

    def __enter__(self) -> Self:
        with self._con_lock:
            self._in_session = True
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        with self._con_lock:
            self._in_session = False
            if self._stack is not None:
                self._stack.close()
                self._stack = None
                self._con = None

    @contextmanager
    def session_connection(
        self, con: duckdb.DuckDBPyConnection | None = None
    ) -> Iterator[duckdb.DuckDBPyConnection]:
        """Yield `con`, a synchronized warm session connection, or a one-shot connection."""
        if con is not None:
            yield con
            return
        if self._in_session:
            with self._con_lock:
                if self._con is None:
                    stack = ExitStack()
                    try:
                        self._con = stack.enter_context(
                            open_connection(self._settings.db_path, read_only=True)
                        )
                    except Exception:
                        stack.close()
                        raise
                    self._stack = stack
                yield self._con
            return
        with open_connection(self._settings.db_path, read_only=True) as one_shot:
            yield one_shot

    def _embed_query(self, query: str) -> list[float]:
        key = " ".join(query.lower().split())
        if (cached := self._query_cache.get(key)) is None:
            cached = self._embedder.embed_query(query)
            self._query_cache.put(key, cached)
        return cached

    def _rankings(
        self,
        con: duckdb.DuckDBPyConnection,
        query: str,
        query_vec: list[float],
        mode: SearchMode,
    ) -> tuple[list[list[str]], list[str]]:
        """Return the candidate rankings to fuse, plus the BM25 list for rank reporting."""
        s = self._settings
        rankings: list[list[str]] = []
        bm25_ids: list[str] = []
        if mode in ("hybrid", "vector"):
            rankings.append(
                vector_candidates(con, query_vec, dim=s.embedding_dim, limit=s.candidates_k)
            )
        if mode in ("hybrid", "bm25"):
            bm25_ids = bm25_candidates(con, query, limit=s.candidates_k)
            if bm25_ids:
                rankings.append(bm25_ids)
        return rankings, bm25_ids

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        mode: SearchMode = "hybrid",
        apply_threshold: bool = True,
        threshold_override: float | None = None,
        con: duckdb.DuckDBPyConnection | None = None,
    ) -> SearchResult:
        """Rank chunks for `query`. Pass `con` to reuse an open read-only connection."""
        started = time.perf_counter()
        s = self._settings
        limit = top_k if top_k is not None else s.top_k
        threshold = s.cosine_threshold if threshold_override is None else threshold_override

        # Check database existence & non-emptiness BEFORE loading/running the ONNX embedder.
        with self.session_connection(con) as db:
            if count_chunks(db) == 0:
                raise IndexEmptyError("The knowledge base is empty. Run `lodestar ingest data/`.")
            query_vec = self._embed_query(query)
            rankings, bm25_ids = self._rankings(db, query, query_vec, mode)
            fused = rrf_fuse(rankings, k=s.rrf_k)
            rows = fetch_chunks_with_cosine(db, list(fused), query_vec, dim=s.embedding_dim)

        eligible = {
            cid: score
            for cid, score in fused.items()
            if cid in rows and not (apply_threshold and rows[cid].cosine_score < threshold)
        }
        bm25_rank = {cid: rank for rank, cid in enumerate(bm25_ids, start=1)}
        chunks = [
            _to_chunk(rows[cid], score, bm25_rank.get(cid))
            for cid, score in select_top_k(eligible, limit)
        ]
        return SearchResult(chunks, int((time.perf_counter() - started) * 1000))


def _to_chunk(row: StoredChunkRow, rrf_score: float, bm25_rank: int | None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=row.chunk_id,
        doc_id=row.doc_id,
        source=row.source,
        locator=row.locator,
        text=row.text,
        cosine_score=round(row.cosine_score, 4),
        bm25_rank=bm25_rank,
        rrf_score=round(rrf_score, 6),
    )
