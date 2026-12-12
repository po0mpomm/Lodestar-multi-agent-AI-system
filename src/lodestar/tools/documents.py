"""Document search and indexed document lookup tools."""

from __future__ import annotations

import re
from contextlib import nullcontext
from pathlib import Path

import duckdb
from pydantic import BaseModel, ConfigDict, Field

from lodestar.config import Settings
from lodestar.errors import DocumentNotFoundError, ToolInputError
from lodestar.retrieval.context import assemble_context, format_context_blocks
from lodestar.retrieval.embedder import Embedder
from lodestar.retrieval.search import HybridRetriever
from lodestar.retrieval.store import (
    list_document_titles,
    lookup_document_passages,
    open_connection,
)
from lodestar.schemas import RetrievedChunk

_UNSAFE_PATH_RE = re.compile(r"(?:\.\.|^[\\/]|\\|^[a-zA-Z]:)")


class SearchDocumentsOutput(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunks: list[RetrievedChunk]
    context: str
    latency_ms: int


class LookupPassage(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    locator: str
    text: str


class LookupDocumentOutput(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    title: str
    source: str
    passages: list[LookupPassage] = Field(default_factory=list)


def search_documents(
    retriever: HybridRetriever,
    embedder: Embedder,
    settings: Settings,
    *,
    query: str,
    top_k: int = 5,
) -> SearchDocumentsOutput:
    """Run hybrid retrieval and return ranked chunks plus delimited context blocks."""
    if not query.strip():
        raise ToolInputError("Search query cannot be empty.")
    clamped_k = max(1, min(10, top_k))
    result = retriever.search(query, top_k=clamped_k)
    passages = assemble_context(
        result.chunks,
        budget_tokens=settings.context_budget_tokens,
        count_tokens=embedder.count_tokens,
    )
    return SearchDocumentsOutput(
        chunks=result.chunks,
        context=format_context_blocks(passages),
        latency_ms=result.latency_ms,
    )


def _match_document(docs: list[tuple[str, str, str]], query_title: str) -> tuple[str, str, str]:
    target = query_title.strip().lower()
    if not target or _UNSAFE_PATH_RE.search(query_title):
        raise ToolInputError("Document title must be a plain title or indexed source, not a path.")

    for doc_id, filename, title in docs:
        if target in (title.lower(), filename.lower(), Path(filename).stem.lower()):
            return doc_id, filename, title

    if "/" in target:
        raise ToolInputError("Document title must be a plain title or indexed source, not a path.")

    target_tokens = {t for t in re.findall(r"[a-z0-9]+", target) if len(t) > 1}
    if target_tokens:
        for doc_id, filename, title in docs:
            cand_tokens = set(re.findall(r"[a-z0-9]+", f"{title} {filename}".lower()))
            if target_tokens.issubset(cand_tokens):
                return doc_id, filename, title

    available = ", ".join(f"{title} ({filename})" for _, filename, title in docs)
    raise DocumentNotFoundError(
        f"No indexed document matched '{query_title}'. Available: {available or 'none'}."
    )


def lookup_document(
    settings: Settings,
    *,
    title: str,
    locator: str | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
) -> LookupDocumentOutput:
    """Look up an indexed document by title/filename and optional page or heading locator."""
    cm = (
        nullcontext(con)
        if con is not None
        else open_connection(settings.db_path, read_only=True, load_fts=False)
    )
    with cm as db:
        docs = list_document_titles(db)
        doc_id, filename, resolved_title = _match_document(docs, title)
        rows = lookup_document_passages(db, doc_id, locator=locator)
    if not rows:
        raise DocumentNotFoundError(
            f"Document '{resolved_title}' has no passages matching locator '{locator}'."
        )
    return LookupDocumentOutput(
        doc_id=doc_id,
        title=resolved_title,
        source=filename,
        passages=[LookupPassage(chunk_id=cid, locator=loc, text=txt) for cid, loc, txt in rows],
    )
