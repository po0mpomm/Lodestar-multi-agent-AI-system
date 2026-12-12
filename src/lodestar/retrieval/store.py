"""DuckDB persistence for documents, chunks, embeddings, and FTS BM25 index."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from lodestar.errors import DatabaseLockError, ExtensionError, IndexEmptyError
from lodestar.schemas import ChunkDraft

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "2"
FTS_IGNORE_REGEX = r"(\.|[^a-z0-9])+"


@dataclass(frozen=True, slots=True)
class StoredDocument:
    doc_id: str
    path: str
    sha256: str
    title: str


@dataclass(frozen=True, slots=True)
class StoredChunkRow:
    chunk_id: str
    doc_id: str
    source: str
    ordinal: int
    locator: str
    text: str
    cosine_score: float


def _load_fts(con: duckdb.DuckDBPyConnection, *, install_if_missing: bool) -> None:
    try:
        if install_if_missing:
            con.execute("INSTALL fts;")
        con.execute("LOAD fts;")
    except duckdb.Error as exc:
        raise ExtensionError(
            "Failed to load DuckDB 'fts' extension. Run `lodestar ingest` once with network "
            f"access to install it. Underlying error: {exc}"
        ) from exc


@contextmanager
def open_connection(
    db_path: Path, *, read_only: bool, load_fts: bool = True
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Open DuckDB with explicit read/write mode and friendly lock error translation."""
    if read_only and not db_path.exists():
        raise IndexEmptyError(
            f"Knowledge base '{db_path}' does not exist yet. Run `lodestar ingest data/` first."
        )
    if not read_only:
        db_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        con = duckdb.connect(str(db_path), read_only=read_only)
    except duckdb.IOException as exc:
        raise DatabaseLockError(
            f"Database '{db_path}' is locked by another process. "
            "Close active `chat` or `ingest` sessions and retry."
        ) from exc
    except duckdb.Error as exc:
        raise DatabaseLockError(f"Could not open DuckDB '{db_path}': {exc}") from exc

    try:
        if load_fts:
            _load_fts(con, install_if_missing=not read_only)
        yield con
    finally:
        con.close()


def ensure_schema(
    con: duckdb.DuckDBPyConnection,
    *,
    embedding_model: str,
    embedding_dim: int,
    chunk_target: int,
    chunk_overlap: int,
) -> bool:
    """Create tables if missing; return True if meta changed and index was reset."""
    con.execute("""
        CREATE TABLE IF NOT EXISTS meta (
            key VARCHAR PRIMARY KEY,
            value VARCHAR NOT NULL
        );
    """)
    existing_meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
    desired = {
        "schema_version": SCHEMA_VERSION,
        "embedding_model": embedding_model,
        "embedding_dim": str(embedding_dim),
        "chunk_target_tokens": str(chunk_target),
        "chunk_overlap_tokens": str(chunk_overlap),
    }

    reset_needed = bool(existing_meta) and any(
        existing_meta.get(k) != v for k, v in desired.items()
    )
    if reset_needed and _fts_exists(con):
        con.execute("PRAGMA drop_fts_index('chunks');")
    con.begin()
    try:
        if reset_needed:
            con.execute("DROP TABLE IF EXISTS chunks;")
            con.execute("DROP TABLE IF EXISTS documents;")
            con.execute("DELETE FROM meta;")

        con.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                doc_id VARCHAR PRIMARY KEY,
                path VARCHAR NOT NULL UNIQUE,
                sha256 VARCHAR NOT NULL,
                title VARCHAR NOT NULL
            );
        """)
        con.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id VARCHAR PRIMARY KEY,
                doc_id VARCHAR NOT NULL,
                ordinal INTEGER NOT NULL,
                locator VARCHAR NOT NULL,
                text VARCHAR NOT NULL,
                text_sha256 VARCHAR NOT NULL,
                embedding FLOAT[{embedding_dim}] NOT NULL
            );
        """)
        for k, v in desired.items():
            con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", [k, v])
        con.commit()
    except Exception:
        con.rollback()
        raise
    return reset_needed


def list_stored_documents(con: duckdb.DuckDBPyConnection) -> list[StoredDocument]:
    rows = con.execute(
        "SELECT doc_id, path, sha256, title FROM documents ORDER BY doc_id"
    ).fetchall()
    return [StoredDocument(doc_id=r[0], path=r[1], sha256=r[2], title=r[3]) for r in rows]


def fetch_chunk_embeddings_by_hash(
    con: duckdb.DuckDBPyConnection, doc_id: str
) -> dict[str, list[float]]:
    rows = con.execute(
        "SELECT text_sha256, embedding FROM chunks WHERE doc_id = ?",
        [doc_id],
    ).fetchall()
    return {r[0]: [float(x) for x in r[1]] for r in rows}


def replace_document(
    con: duckdb.DuckDBPyConnection,
    *,
    doc_id: str,
    path: str,
    sha256: str,
    title: str,
    chunks: list[ChunkDraft],
    embeddings: list[list[float]],
) -> None:
    """Atomically replace a document and all of its chunks in one transaction."""
    con.begin()
    try:
        con.execute("DELETE FROM chunks WHERE doc_id = ?", [doc_id])
        con.execute("DELETE FROM documents WHERE doc_id = ?", [doc_id])
        con.execute(
            "INSERT INTO documents (doc_id, path, sha256, title) VALUES (?, ?, ?, ?)",
            [doc_id, path, sha256, title],
        )
        if chunks:
            rows = [
                (
                    f"{c.doc_id}:{c.ordinal}",
                    c.doc_id,
                    c.ordinal,
                    c.locator,
                    c.text,
                    c.text_sha256,
                    emb,
                )
                for c, emb in zip(chunks, embeddings, strict=True)
            ]
            con.executemany(
                "INSERT INTO chunks "
                "(chunk_id, doc_id, ordinal, locator, text, text_sha256, embedding) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        con.commit()
    except Exception:
        con.rollback()
        raise


def delete_documents(con: duckdb.DuckDBPyConnection, doc_ids: list[str]) -> None:
    if not doc_ids:
        return
    placeholders = ", ".join("?" for _ in doc_ids)
    con.begin()
    try:
        con.execute(f"DELETE FROM chunks WHERE doc_id IN ({placeholders})", doc_ids)
        con.execute(f"DELETE FROM documents WHERE doc_id IN ({placeholders})", doc_ids)
        con.commit()
    except Exception:
        con.rollback()
        raise


def rebuild_fts_index(con: duckdb.DuckDBPyConnection) -> None:
    """Rebuild DuckDB's BM25 index with digit preservation."""
    count_row = con.execute("SELECT COUNT(*) FROM chunks").fetchone()
    if count_row and count_row[0] > 0:
        con.execute(
            f"PRAGMA create_fts_index('chunks', 'chunk_id', 'text', "
            f"ignore='{FTS_IGNORE_REGEX}', overwrite=1);"
        )
    elif _fts_exists(con):
        con.execute("PRAGMA drop_fts_index('chunks');")
    con.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
        ["fts_built_at", datetime.now(UTC).isoformat()],
    )


def get_fts_built_at(con: duckdb.DuckDBPyConnection) -> str | None:
    """Return ISO timestamp of the last FTS rebuild, or None if missing."""
    try:
        row = con.execute("SELECT value FROM meta WHERE key = 'fts_built_at'").fetchone()
        return str(row[0]) if row else None
    except duckdb.Error:
        return None


def _fts_exists(con: duckdb.DuckDBPyConnection) -> bool:
    row = con.execute(
        "SELECT COUNT(*) FROM information_schema.schemata WHERE schema_name = 'fts_main_chunks'"
    ).fetchone()
    return bool(row and row[0] > 0)


def count_chunks(con: duckdb.DuckDBPyConnection) -> int:
    row = con.execute("SELECT COUNT(*) FROM chunks").fetchone()
    return int(row[0]) if row else 0


def vector_candidates(
    con: duckdb.DuckDBPyConnection,
    query_vec: list[float],
    *,
    dim: int,
    limit: int,
) -> list[str]:
    rows = con.execute(
        f"SELECT chunk_id FROM chunks "
        f"ORDER BY array_cosine_similarity(embedding, ?::FLOAT[{dim}]) DESC NULLS LAST LIMIT ?",
        [query_vec, limit],
    ).fetchall()
    return [r[0] for r in rows]


def bm25_candidates(
    con: duckdb.DuckDBPyConnection,
    query_text: str,
    *,
    limit: int,
) -> list[str]:
    cleaned = query_text.strip()
    if not cleaned or not _fts_exists(con):
        return []
    try:
        rows = con.execute(
            """
            SELECT chunk_id
            FROM (
                SELECT chunk_id, fts_main_chunks.match_bm25(chunk_id, ?) AS score
                FROM chunks
            )
            WHERE score IS NOT NULL
            ORDER BY score DESC
            LIMIT ?
            """,
            [cleaned, limit],
        ).fetchall()
        return [r[0] for r in rows]
    except duckdb.Error as exc:
        logger.debug("BM25 candidate query returned no results for %r: %s", cleaned, exc)
        return []


def fetch_chunks_with_cosine(
    con: duckdb.DuckDBPyConnection,
    chunk_ids: list[str],
    query_vec: list[float],
    *,
    dim: int,
) -> dict[str, StoredChunkRow]:
    if not chunk_ids:
        return {}
    placeholders = ", ".join("?" for _ in chunk_ids)
    sql = f"""
        SELECT
            c.chunk_id,
            c.doc_id,
            d.path,
            c.ordinal,
            c.locator,
            c.text,
            array_cosine_similarity(c.embedding, ?::FLOAT[{dim}]) AS cosine_score
        FROM chunks c
        JOIN documents d ON c.doc_id = d.doc_id
        WHERE c.chunk_id IN ({placeholders})
    """
    rows = con.execute(sql, [query_vec, *chunk_ids]).fetchall()
    return {
        r[0]: StoredChunkRow(
            chunk_id=r[0],
            doc_id=r[1],
            source=str(r[2]),
            ordinal=int(r[3]),
            locator=r[4],
            text=r[5],
            cosine_score=float(r[6]),
        )
        for r in rows
    }


def list_document_titles(con: duckdb.DuckDBPyConnection) -> list[tuple[str, str, str]]:
    """Return (doc_id, relative_source_path, title) for all indexed documents."""
    rows = con.execute("SELECT doc_id, path, title FROM documents ORDER BY title, path").fetchall()
    return [(r[0], str(r[1]), r[2]) for r in rows]


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def lookup_document_passages(
    con: duckdb.DuckDBPyConnection,
    doc_id: str,
    *,
    locator: str | None = None,
    max_chars: int = 4000,
) -> list[tuple[str, str, str]]:
    """Return (chunk_id, locator, text) for a document, optionally filtered by locator."""
    if locator:
        escaped = _escape_like(locator.lower())
        rows = con.execute(
            "SELECT chunk_id, locator, text FROM chunks "
            "WHERE doc_id = ? AND lower(locator) LIKE ? ESCAPE '\\' ORDER BY ordinal",
            [doc_id, f"%{escaped}%"],
        ).fetchall()
    else:
        rows = con.execute(
            "SELECT chunk_id, locator, text FROM chunks WHERE doc_id = ? ORDER BY ordinal",
            [doc_id],
        ).fetchall()

    selected: list[tuple[str, str, str]] = []
    total_chars = 0
    for chunk_id, loc, text in rows:
        if total_chars + len(text) > max_chars and selected:
            break
        selected.append((chunk_id, loc, text))
        total_chars += len(text)
    return selected
