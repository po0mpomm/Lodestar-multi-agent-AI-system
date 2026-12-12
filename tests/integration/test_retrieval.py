"""Integration tests for HybridRetriever against DuckDB."""

from __future__ import annotations

from pathlib import Path

import pytest

from lodestar.config import Settings
from lodestar.errors import IndexEmptyError
from lodestar.ingestion.pipeline import ingest_directory
from lodestar.retrieval.embedder import FakeEmbedder
from lodestar.retrieval.search import HybridRetriever


def test_hybrid_retriever_modes_threshold_and_session_reuse(tmp_path: Path) -> None:
    db_path = tmp_path / "ret.duckdb"
    settings = Settings(db_path=db_path, cosine_threshold=0.1)
    embedder = FakeEmbedder()

    retriever = HybridRetriever(settings, embedder)
    with pytest.raises(IndexEmptyError):
        retriever.search("revenue")

    ingest_directory(Path("data"), settings, embedder)

    res_hybrid = retriever.search("FY2025 revenue 48.0 million USD", top_k=3)
    assert len(res_hybrid.chunks) > 0
    assert res_hybrid.chunks[0].source == "q4_annual_report_2025.pdf"

    res_empty = retriever.search(
        "quantum entanglement superconductivity",
        threshold_override=0.95,
    )
    assert res_empty.chunks == []

    # Warm session context manager reuses one read-only DuckDB connection across queries.
    with HybridRetriever(settings, embedder) as warm:
        r1 = warm.search("FY2025 revenue 48.0 million")
        r2 = warm.search("SEV1 security incident 15 minutes")
        assert r1.chunks and r2.chunks


def test_hybrid_retriever_fails_fast_without_embedding_when_db_missing(tmp_path: Path) -> None:
    class CountingEmbedder(FakeEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def embed_query(self, text: str) -> list[float]:
            self.calls += 1
            return super().embed_query(text)

    emb = CountingEmbedder()
    ret = HybridRetriever(Settings(db_path=tmp_path / "missing.duckdb"), emb)
    with pytest.raises(IndexEmptyError):
        ret.search("revenue")
    assert emb.calls == 0
