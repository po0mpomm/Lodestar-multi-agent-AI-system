"""Integration tests for incremental ingestion, deduplication, FTS sync, and schema resets."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from lodestar.config import Settings
from lodestar.errors import ToolInputError
from lodestar.ingestion.loaders import LOADERS
from lodestar.ingestion.pipeline import ingest_directory
from lodestar.retrieval.embedder import FakeEmbedder
from lodestar.retrieval.store import (
    _fts_exists,
    bm25_candidates,
    count_chunks,
    ensure_schema,
    get_fts_built_at,
    list_document_titles,
    open_connection,
)
from lodestar.tools.documents import lookup_document


def test_incremental_ingestion_and_digit_fts(tmp_path: Path) -> None:
    corpus = tmp_path / "docs"
    shutil.copytree(Path("data"), corpus)

    db_path = tmp_path / "test.duckdb"
    settings = Settings(db_path=db_path, chunk_target_tokens=80, chunk_overlap_tokens=15)
    embedder = FakeEmbedder()

    expected_docs = sum(1 for p in corpus.rglob("*") if p.is_file() and p.suffix.lower() in LOADERS)

    # 1. Initial ingest (empty/scanned files are skipped cleanly)
    r1 = ingest_directory(corpus, settings, embedder)
    assert r1.added >= 7
    assert r1.added + r1.skipped == expected_docs
    assert r1.updated == 0
    assert r1.chunks_embedded > 0

    # 2. Second run skips everything
    r2 = ingest_directory(corpus, settings, embedder)
    assert r2.added == 0
    assert r2.updated == 0
    assert r2.skipped == expected_docs
    assert r2.chunks_embedded == 0

    # 3. Append a new paragraph -> reuses unchanged chunks, embeds only new
    note = corpus / "architecture_note.md"
    extra = "\n\n## New Section\n\nExtra paragraph for 2026.\n"
    note.write_text(note.read_text(encoding="utf-8") + extra, encoding="utf-8")
    r3 = ingest_directory(corpus, settings, embedder)
    assert r3.updated == 1
    assert r3.skipped == expected_docs - 1
    assert r3.chunks_reused >= 1
    assert r3.chunks_embedded >= 1

    # 4. Delete a file -> removed from DuckDB
    (corpus / "product_faq.txt").unlink()
    r4 = ingest_directory(corpus, settings, embedder)
    assert r4.removed == 1

    # 5. Digit-preserving BM25 works in read-only mode
    with open_connection(db_path, read_only=True) as con:
        assert count_chunks(con) > 0
        hits_2025 = bm25_candidates(con, "2025", limit=5)
        assert len(hits_2025) > 0


def test_schema_meta_reset_and_mid_ingest_fts_consistency(tmp_path: Path) -> None:
    db_path = tmp_path / "meta.duckdb"
    with open_connection(db_path, read_only=False) as con:
        r1 = ensure_schema(
            con,
            embedding_model="m1",
            embedding_dim=384,
            chunk_target=400,
            chunk_overlap=60,
        )
        r2 = ensure_schema(
            con,
            embedding_model="m1",
            embedding_dim=384,
            chunk_target=250,
            chunk_overlap=40,
        )
    assert r1 is False
    assert r2 is True

    # Failing on a corrupt PDF still rebuilds FTS for already-committed documents.
    docs = tmp_path / "partial"
    docs.mkdir()
    (docs / "a_good.txt").write_text("Alpha revenue 2025 is 48 million.", encoding="utf-8")
    (docs / "z_corrupt.pdf").write_bytes(b"not a pdf")
    settings = Settings(db_path=tmp_path / "partial.duckdb", cosine_threshold=-1.0)
    with pytest.raises(ToolInputError):
        ingest_directory(docs, settings, FakeEmbedder())
    with open_connection(settings.db_path, read_only=True) as con:
        assert count_chunks(con) == 1
        assert _fts_exists(con) is True
        assert get_fts_built_at(con) is not None


def test_duplicate_basenames_disambiguated_and_empty_files_handled(tmp_path: Path) -> None:
    corp = tmp_path / "corp"
    (corp / "2024").mkdir(parents=True)
    (corp / "2025").mkdir(parents=True)
    (corp / "2024" / "report.txt").write_text("FY2024 revenue was 40 million.", encoding="utf-8")
    (corp / "2025" / "report.txt").write_text("FY2025 revenue was 48 million.", encoding="utf-8")
    (corp / "empty_guide.txt").write_text("", encoding="utf-8")

    settings = Settings(db_path=tmp_path / "dup.duckdb", cosine_threshold=-1.0)
    emb = FakeEmbedder()
    rep = ingest_directory(corp, settings, emb)
    assert rep.added == 2
    assert rep.skipped == 1

    with open_connection(settings.db_path, read_only=True) as con:
        docs = list_document_titles(con)
    assert {src for _, src, _ in docs} == {"2024/report.txt", "2025/report.txt"}

    lk_2025 = lookup_document(settings, title="2025 report")
    assert lk_2025.source == "2025/report.txt"
    assert "48 million" in lk_2025.passages[0].text

    # Emptying an already-indexed file removes it without double-counting in `skipped`.
    (corp / "2024" / "report.txt").write_text("", encoding="utf-8")
    rep2 = ingest_directory(corp, settings, emb)
    assert rep2.removed == 1
    assert rep2.skipped == 2  # empty_guide.txt (new/empty) + unchanged 2025/report.txt
