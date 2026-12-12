"""Agno-facing tool callables. Each call is traced into the active request ledger."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from lodestar.config import Settings
from lodestar.errors import DatabaseLockError, ExtensionError, IndexEmptyError, LodestarError
from lodestar.ledger import current_ledger
from lodestar.retrieval.context import AssembledPassage, format_context_blocks
from lodestar.retrieval.embedder import Embedder
from lodestar.retrieval.search import HybridRetriever
from lodestar.schemas import RetrievedChunk, ToolCall
from lodestar.tools import documents as doc_tools
from lodestar.tools.calculator import evaluate_expression
from lodestar.tools.web_search import WebSearchProvider

ToolFn = Callable[..., str]


_FATAL_TOOL_ERRORS = (IndexEmptyError, DatabaseLockError, ExtensionError)


def _traced(name: str, arguments: dict[str, Any], body: Callable[[], str]) -> str:
    """Run a tool body, record it in the ledger, and turn recoverable errors into model text."""
    started = time.perf_counter()
    error: str | None = None
    try:
        return body()
    except _FATAL_TOOL_ERRORS as exc:
        error = str(exc)
        if (ledger := current_ledger()) is not None:
            ledger.record_fatal_error(exc)
        raise
    except LodestarError as exc:
        error = str(exc)
        return f"ERROR: {error}"
    finally:
        if (ledger := current_ledger()) is not None:
            ledger.record_tool_call(
                ToolCall(
                    name=name,
                    arguments=arguments,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    ok=error is None,
                    error=error,
                )
            )


def _remember(chunks: list[RetrievedChunk]) -> None:
    if (ledger := current_ledger()) is not None:
        ledger.record_chunks(chunks)


def build_retriever_tools(
    retriever: HybridRetriever, embedder: Embedder, settings: Settings
) -> list[ToolFn]:
    """Document-only tools; the Retriever agent never sees anything else."""

    def search_documents(query: str, top_k: int = 5) -> str:
        """Search the indexed knowledge base using hybrid vector + keyword retrieval."""

        def body() -> str:
            out = doc_tools.search_documents(
                retriever, embedder, settings, query=query, top_k=top_k
            )
            _remember(out.chunks)
            # Return ONLY delimited, budget-capped context to the LLM (never raw unescaped chunks).
            return json.dumps(
                {
                    "context": out.context,
                    "chunks_found": len(out.chunks),
                    "latency_ms": out.latency_ms,
                }
            )

        return _traced("search_documents", {"query": query, "top_k": top_k}, body)

    def lookup_document(title: str, locator: str | None = None) -> str:
        """Look up passages from a specific indexed document by title and optional locator."""

        def body() -> str:
            with retriever.session_connection() as con:
                out = doc_tools.lookup_document(settings, title=title, locator=locator, con=con)
            _remember(
                [
                    RetrievedChunk(
                        chunk_id=p.chunk_id,
                        doc_id=out.doc_id,
                        source=out.source,
                        locator=p.locator,
                        text=p.text,
                        cosine_score=None,
                        rrf_score=None,
                    )
                    for p in out.passages
                ]
            )
            passages = [
                AssembledPassage(
                    doc_id=out.doc_id,
                    source=out.source,
                    locator=p.locator,
                    chunk_ids=(p.chunk_id,),
                    text=p.text,
                    best_rank=idx,
                )
                for idx, p in enumerate(out.passages)
            ]
            return json.dumps(
                {
                    "doc_id": out.doc_id,
                    "title": out.title,
                    "source": out.source,
                    "context": format_context_blocks(passages),
                    "passages_found": len(out.passages),
                }
            )

        return _traced("lookup_document", {"title": title, "locator": locator}, body)

    return [search_documents, lookup_document]


def build_general_tools(provider: WebSearchProvider) -> list[ToolFn]:
    """Non-document tools for the General agent."""

    def calculator(expression: str) -> str:
        """Evaluate a safe arithmetic or percentage expression (e.g. '18% of 2450')."""

        def body() -> str:
            result = evaluate_expression(expression)
            return json.dumps({"value": result.value, "normalised": result.normalised})

        return _traced("calculator", {"expression": expression}, body)

    def web_search(query: str) -> str:
        """Search mocked web fixtures when external general information is requested."""
        return _traced(
            "web_search", {"query": query}, lambda: provider.search(query).model_dump_json()
        )

    return [calculator, web_search]
