"""Agno AgentOS server and lightweight local browser UI (`lodestar serve`)."""

from __future__ import annotations

import asyncio
import importlib.util
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from agno.agent import Agent
from agno.models.openrouter import OpenRouter
from agno.workflow import Workflow
from agno.workflow.types import WorkflowExecutionInput
from pydantic import BaseModel, ConfigDict, Field

from lodestar.agents.models import AgentRunner
from lodestar.agents.prompts import GENERAL_INSTRUCTIONS, RETRIEVER_INSTRUCTIONS
from lodestar.config import Settings
from lodestar.coordinator.factory import RuntimeContext, build_runtime
from lodestar.errors import (
    BudgetExceededError,
    ConfigError,
    DatabaseLockError,
    DocumentNotFoundError,
    ExtensionError,
    IndexEmptyError,
    LodestarError,
    ModelUnavailableError,
    ToolInputError,
)
from lodestar.retrieval.embedder import Embedder
from lodestar.retrieval.store import count_chunks, list_document_titles, open_connection
from lodestar.schemas import AssistantResponse

if TYPE_CHECKING:
    from agno.os import AgentOS
    from fastapi import FastAPI

_UI_ASSET = Path(__file__).resolve().parent / "static" / "ui.html"
_PREVIEW_CHARS = 160
_UI_INSTALL_HINT = "Agno AgentOS UI dependencies are missing. Run: pip install -e '.[ui]'"
_UI_SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": (
        "default-src 'none'; "
        "style-src 'unsafe-inline'; "
        "script-src 'unsafe-inline'; "
        "connect-src 'self'; "
        "img-src 'self' data:; "
        "base-uri 'none'; "
        "frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}
_ERROR_STATUS_MAP: tuple[tuple[type[LodestarError], int], ...] = (
    (ToolInputError, 400),
    (DocumentNotFoundError, 404),
    (BudgetExceededError, 429),
    (ModelUnavailableError, 502),
    (IndexEmptyError, 503),
    (DatabaseLockError, 503),
    (ConfigError, 503),
    (ExtensionError, 503),
)


class AskRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    query: str = Field(min_length=1, max_length=2000)


class ServerStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    api_key_configured: bool
    primary_model: str
    fallback_model: str
    indexed_documents: int
    indexed_chunks: int
    documents: list[str] = Field(default_factory=list)


def _error_status(exc: LodestarError) -> int:
    for err_type, code in _ERROR_STATUS_MAP:
        if isinstance(exc, err_type):
            return code
    return 500


@lru_cache(maxsize=1)
def _load_ui_html() -> str:
    return _UI_ASSET.read_text(encoding="utf-8")


def _md_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def format_response_markdown(resp: AssistantResponse) -> str:
    """Format an `AssistantResponse` cleanly for Agno Control Plane workflow output."""
    status = "grounded" if resp.grounded else "ungrounded"
    agents = ", ".join(resp.agents) if resp.agents else "none"
    lines = [
        resp.answer,
        "",
        "---",
        (
            f"**Status:** `{status}` | **Agents:** `{agents}` | "
            f"**Route:** `{resp.route.value}` ({resp.route_source}: {resp.route_reason})"
        ),
        (
            f"**Model:** `{resp.model}` | **Requests:** {resp.model_requests} | "
            f"**Latency:** {resp.latency_ms} ms"
        ),
        "",
    ]
    if resp.chunks:
        lines.extend(
            [
                f"### Retrieved Chunks ({len(resp.chunks)})",
                "",
                "| Chunk ID | Source | Locator | Cosine | RRF | Preview |",
                "|---|---|---|---:|---:|---|",
            ]
        )
        for chunk in resp.chunks:
            cos = f"{chunk.cosine_score:.3f}" if chunk.cosine_score is not None else "-"
            rrf = f"{chunk.rrf_score:.4f}" if chunk.rrf_score is not None else "-"
            preview = _md_cell(chunk.text[:_PREVIEW_CHARS])
            if len(chunk.text) > _PREVIEW_CHARS:
                preview += "..."
            lines.append(
                f"| `{_md_cell(chunk.chunk_id)}` | {_md_cell(chunk.source)} | "
                f"{_md_cell(chunk.locator)} | {cos} | {rrf} | {preview} |"
            )
    else:
        lines.append("_Retrieved Chunks: none (retrieval skipped or no match)._")

    if resp.tool_calls:
        lines.extend(["", "### Tool Calls", ""])
        for tc in resp.tool_calls:
            outcome = "ok" if tc.ok else f"error: {tc.error}"
            lines.append(f"- `{tc.name}` ({tc.latency_ms} ms) — {outcome}")
    return "\n".join(lines)


def _extract_query(execution_input: WorkflowExecutionInput) -> str:
    raw = execution_input.input
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, dict):
        for key in ("query", "message", "input", "prompt"):
            val = raw.get(key)
            if isinstance(val, str):
                return val.strip()
    if isinstance(raw, BaseModel):
        dumped = raw.model_dump()
        for key in ("query", "message", "input", "prompt"):
            val = dumped.get(key)
            if isinstance(val, str):
                return val.strip()
    return str(raw or "").strip()


def _build_agno_model(settings: Settings) -> OpenRouter:
    return OpenRouter(
        id=settings.primary_model,
        api_key=settings.openrouter_api_key.get_secret_value() or None,
        temperature=0.0,
        timeout=settings.model_timeout_s,
        max_retries=0,
        default_headers={"X-Title": "Lodestar"},
    )


def _build_agents(settings: Settings, runtime: RuntimeContext) -> list[Agent]:
    retriever_agent = Agent(
        id="retriever-agent",
        name="Retriever Agent",
        description="Searches and looks up indexed DuckDB documents with hybrid RAG.",
        model=_build_agno_model(settings),
        instructions=list(RETRIEVER_INSTRUCTIONS),
        tools=list(runtime.retriever_tools),
        tool_call_limit=settings.max_tool_iterations,
        markdown=True,
    )
    general_agent = Agent(
        id="general-agent",
        name="General Agent",
        description="Handles general reasoning, safe AST arithmetic, and mocked web search.",
        model=_build_agno_model(settings),
        instructions=list(GENERAL_INSTRUCTIONS),
        tools=list(runtime.general_tools),
        tool_call_limit=settings.max_tool_iterations,
        markdown=True,
    )
    return [retriever_agent, general_agent]


def _build_coordinator_workflow(runtime: RuntimeContext) -> Workflow:
    async def run_coordinator(workflow: Workflow, execution_input: WorkflowExecutionInput) -> str:
        _ = workflow
        query = _extract_query(execution_input)
        resp = await asyncio.to_thread(runtime.coordinator.run, query)
        return format_response_markdown(resp)

    return Workflow(
        id="lodestar-coordinator",
        name="Lodestar Coordinator",
        description=(
            "Routes queries across math, general, document RAG, and two-step hybrid paths "
            "with visible retrieved chunks and tool traces."
        ),
        steps=run_coordinator,
        telemetry=False,
    )


def _read_status(settings: Settings) -> ServerStatus:
    docs: list[str] = []
    chunks = 0
    if settings.db_path.exists():
        try:
            with open_connection(settings.db_path, read_only=True, load_fts=False) as con:
                chunks = count_chunks(con)
                docs = sorted(filename for _, filename, _ in list_document_titles(con))
        except LodestarError:
            pass
    return ServerStatus(
        api_key_configured=bool(settings.openrouter_api_key.get_secret_value()),
        primary_model=settings.primary_model,
        fallback_model=settings.fallback_model,
        indexed_documents=len(docs),
        indexed_chunks=chunks,
        documents=docs,
    )


def create_agent_os(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    runner: AgentRunner | None = None,
) -> AgentOS:
    """Construct the Agno AgentOS instance backed by a single warm Lodestar runtime."""
    try:
        from agno.os import AgentOS as AgnoAgentOS  # noqa: PLC0415
        from fastapi import FastAPI, HTTPException  # noqa: PLC0415
        from fastapi.responses import HTMLResponse  # noqa: PLC0415
    except ImportError as exc:
        raise ConfigError(_UI_INSTALL_HINT) from exc

    active_settings = settings or Settings()
    runtime = build_runtime(active_settings, embedder=embedder, runner=runner)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        with runtime.retriever:
            yield

    base_app = FastAPI(
        title="Lodestar Research Assistant",
        description="Multi-agent research assistant with hybrid DuckDB RAG and typed tools.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @base_app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
    async def local_ui() -> HTMLResponse:
        return HTMLResponse(content=_load_ui_html(), headers=_UI_SECURITY_HEADERS)

    @base_app.get("/api/status", response_model=ServerStatus, tags=["Lodestar"])
    async def api_status() -> ServerStatus:
        return await asyncio.to_thread(_read_status, active_settings)

    @base_app.post("/api/ask", response_model=AssistantResponse, tags=["Lodestar"])
    async def api_ask(payload: AskRequest) -> AssistantResponse:
        try:
            return await asyncio.to_thread(runtime.coordinator.run, payload.query)
        except LodestarError as exc:
            raise HTTPException(status_code=_error_status(exc), detail=str(exc)) from exc

    return AgnoAgentOS(
        id="lodestar",
        name="Lodestar Research Assistant",
        description="Multi-agent research assistant powered by Agno, OpenRouter, and DuckDB.",
        version="0.1.0",
        agents=[*_build_agents(active_settings, runtime)],
        workflows=[_build_coordinator_workflow(runtime)],
        base_app=base_app,
        on_route_conflict="preserve_agentos",
        telemetry=False,
    )


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    runner: AgentRunner | None = None,
) -> FastAPI:
    """Return the configured FastAPI application for AgentOS serving or TestClient testing."""
    return create_agent_os(settings, embedder=embedder, runner=runner).get_app()


def serve_agent_os(
    settings: Settings,
    *,
    host: str = "127.0.0.1",
    port: int = 7777,
) -> None:
    """Start the local Agno AgentOS + Web UI server (bound to localhost by default)."""
    if importlib.util.find_spec("uvicorn") is None:
        raise ConfigError(_UI_INSTALL_HINT)

    agent_os = create_agent_os(settings)
    agent_os.serve(app=agent_os.get_app(), host=host, port=port)
