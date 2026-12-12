"""Offline incremental ingestion pipeline with file-hash and chunk-hash deduplication."""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

from lodestar.config import Settings
from lodestar.ingestion.chunker import split_sections
from lodestar.ingestion.loaders import LOADERS, load_document
from lodestar.retrieval.embedder import Embedder
from lodestar.retrieval.store import (
    delete_documents,
    ensure_schema,
    fetch_chunk_embeddings_by_hash,
    list_stored_documents,
    open_connection,
    rebuild_fts_index,
    replace_document,
)
from lodestar.schemas import ChunkDraft, IngestReport

logger = logging.getLogger(__name__)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _doc_id_for_path(path: Path, root: Path) -> str:
    rel = path.relative_to(root).as_posix()
    return hashlib.sha256(rel.encode("utf-8")).hexdigest()[:12]


def _scan_supported_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Ingestion directory not found: {directory}")
    root_resolved = directory.resolve()
    files: list[Path] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in LOADERS:
            continue
        # Block symlinks that escape the target ingestion directory.
        if not path.resolve().is_relative_to(root_resolved):
            continue
        files.append(path)
    return files


_EMBED_BATCH_SIZE = 64


def _embed_with_reuse(
    drafts: list[ChunkDraft],
    cached_vecs: dict[str, list[float]],
    embedder: Embedder,
) -> tuple[list[list[float]], int, int]:
    to_embed_indices: list[int] = []
    to_embed_texts: list[str] = []
    embeddings: list[list[float]] = [[] for _ in drafts]
    reused = 0

    for idx, draft in enumerate(drafts):
        reused_vec = cached_vecs.get(draft.text_sha256)
        if reused_vec is not None:
            embeddings[idx] = reused_vec
            reused += 1
        else:
            to_embed_indices.append(idx)
            to_embed_texts.append(draft.text)

    for start in range(0, len(to_embed_texts), _EMBED_BATCH_SIZE):
        batch_texts = to_embed_texts[start : start + _EMBED_BATCH_SIZE]
        batch_indices = to_embed_indices[start : start + _EMBED_BATCH_SIZE]
        new_vecs = embedder.embed_passages(batch_texts)
        for idx, vec in zip(batch_indices, new_vecs, strict=True):
            embeddings[idx] = vec
    return embeddings, len(to_embed_texts), reused


def ingest_directory(
    directory: Path,
    settings: Settings,
    embedder: Embedder,
) -> IngestReport:
    """Ingest supported documents into DuckDB, skipping unchanged and reusing chunk vectors."""
    t0 = time.perf_counter()
    files = _scan_supported_files(directory)
    added = updated = skipped = removed = chunks_embedded = chunks_reused = 0
    changed_any = False

    with open_connection(settings.db_path, read_only=False) as con:
        changed_any = ensure_schema(
            con,
            embedding_model=settings.embedding_model,
            embedding_dim=settings.embedding_dim,
            chunk_target=settings.chunk_target_tokens,
            chunk_overlap=settings.chunk_overlap_tokens,
        )
        existing = {d.doc_id: d for d in list_stored_documents(con)}
        seen_ids: set[str] = set()

        try:
            for path in files:
                doc_id = _doc_id_for_path(path, directory)
                seen_ids.add(doc_id)
                file_hash = _file_sha256(path)
                prev = existing.get(doc_id)
                if prev is not None and prev.sha256 == file_hash:
                    skipped += 1
                    continue

                title, sections = load_document(path)
                drafts = split_sections(
                    sections,
                    doc_id=doc_id,
                    target_tokens=settings.chunk_target_tokens,
                    overlap_tokens=settings.chunk_overlap_tokens,
                    hard_cap_tokens=settings.chunk_hard_cap_tokens,
                    count_tokens=embedder.count_tokens,
                )
                if not drafts:
                    # Skip empty or image-only files so they never pollute titles/routing as ghosts.
                    logger.warning("Skipping %s: no extractable text chunks.", path.name)
                    seen_ids.discard(doc_id)
                    if prev is None:
                        skipped += 1
                    continue

                cached = fetch_chunk_embeddings_by_hash(con, doc_id) if prev is not None else {}
                embeddings, n_emb, n_reused = _embed_with_reuse(drafts, cached, embedder)
                chunks_embedded += n_emb
                chunks_reused += n_reused

                replace_document(
                    con,
                    doc_id=doc_id,
                    path=path.relative_to(directory).as_posix(),
                    sha256=file_hash,
                    title=title,
                    chunks=drafts,
                    embeddings=embeddings,
                )
                changed_any = True
                added += int(prev is None)
                updated += int(prev is not None)

            stale_ids = [doc_id for doc_id in existing if doc_id not in seen_ids]
            if stale_ids:
                delete_documents(con, stale_ids)
                removed = len(stale_ids)
                changed_any = True
        finally:
            # Always keep FTS in sync with committed rows even if a later file fails to load.
            if changed_any:
                rebuild_fts_index(con)

    return IngestReport(
        added=added,
        updated=updated,
        skipped=skipped,
        removed=removed,
        chunks_embedded=chunks_embedded,
        chunks_reused=chunks_reused,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
