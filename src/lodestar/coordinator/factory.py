"""Shared runtime assembly for both the CLI and the Agno AgentOS server."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from lodestar.agents.general import GeneralAgent
from lodestar.agents.models import AgentRunner, AgnoRunner
from lodestar.agents.retriever import RetrieverAgent
from lodestar.config import Settings
from lodestar.coordinator.classifier import LLMClassifier
from lodestar.coordinator.coordinator import Coordinator
from lodestar.coordinator.rules import RuleRouter
from lodestar.errors import LodestarError
from lodestar.retrieval.embedder import Embedder, FastEmbedder
from lodestar.retrieval.search import HybridRetriever
from lodestar.retrieval.store import list_document_titles, open_connection
from lodestar.tools.registry import ToolFn, build_general_tools, build_retriever_tools
from lodestar.tools.web_search import MockWebSearch


@dataclass(frozen=True, slots=True)
class RuntimeContext:
    """Warm, request-ready objects shared across a CLI session or AgentOS server lifespan."""

    coordinator: Coordinator
    retriever: HybridRetriever
    embedder: Embedder
    runner: AgentRunner
    retriever_tools: tuple[ToolFn, ...]
    general_tools: tuple[ToolFn, ...]


def indexed_document_titles(settings: Settings) -> list[str]:
    """Return indexed document titles for routing hints, or an empty list if unindexed."""
    if not settings.db_path.exists():
        return []
    try:
        with open_connection(settings.db_path, read_only=True, load_fts=False) as con:
            return [title for _, _, title in list_document_titles(con)]
    except LodestarError:
        return []


def build_runtime(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    runner: AgentRunner | None = None,
) -> RuntimeContext:
    """Assemble lazy, request-ready runtime components without opening DuckDB yet."""
    active_embedder = embedder or FastEmbedder(settings.embedding_model, settings.embedding_dim)
    active_runner = runner or AgnoRunner(settings)
    titles = indexed_document_titles(settings)
    rules = RuleRouter(doc_titles=titles)

    retriever = HybridRetriever(settings, active_embedder)
    ret_tools = build_retriever_tools(retriever, active_embedder, settings)
    gen_tools = build_general_tools(MockWebSearch())
    coordinator = Coordinator(
        settings=settings,
        rule_router=rules,
        classifier=LLMClassifier(active_runner, settings, rules, titles),
        retriever_agent=RetrieverAgent(active_runner, ret_tools),
        general_agent=GeneralAgent(active_runner, gen_tools),
    )
    return RuntimeContext(
        coordinator=coordinator,
        retriever=retriever,
        embedder=active_embedder,
        runner=active_runner,
        retriever_tools=tuple(ret_tools),
        general_tools=tuple(gen_tools),
    )


@contextmanager
def open_runtime(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    runner: AgentRunner | None = None,
) -> Iterator[RuntimeContext]:
    """Yield a warm `RuntimeContext` backed by a lazily opened read-only DuckDB connection."""
    runtime = build_runtime(settings, embedder=embedder, runner=runner)
    with runtime.retriever:
        yield runtime
