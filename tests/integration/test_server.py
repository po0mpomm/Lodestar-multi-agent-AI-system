"""Integration tests for the Agno AgentOS server, coordinator workflow, and local Web UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from agno.workflow.types import WorkflowExecutionInput
from fastapi.testclient import TestClient
from pydantic import BaseModel
from typer.testing import CliRunner

from lodestar.cli import app as cli_app
from lodestar.config import Settings
from lodestar.errors import (
    BudgetExceededError,
    DocumentNotFoundError,
    LodestarError,
    ModelUnavailableError,
)
from lodestar.ingestion.pipeline import ingest_directory
from lodestar.retrieval.embedder import FakeEmbedder
from lodestar.schemas import AssistantResponse, Route, ToolCall
from lodestar.server import (
    _error_status,
    _extract_query,
    create_agent_os,
    create_app,
    format_response_markdown,
)
from lodestar.testing import StubAgentRunner


def _make_settings(tmp_path: Path, *, ingest: bool = True) -> Settings:
    settings = Settings(
        db_path=tmp_path / "server.duckdb",
        log_path=tmp_path / "logs" / "routing.jsonl",
        cosine_threshold=0.05,
    )
    if ingest:
        ingest_directory(Path("data"), settings, FakeEmbedder())
    return settings


def test_agent_os_discovery_and_agent_isolation(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    agent_os = create_agent_os(settings, embedder=FakeEmbedder(), runner=StubAgentRunner())

    # Verify structural tool separation on registered Agno agents.
    agents_by_id = {agent.id: agent for agent in agent_os.agents or []}
    assert set(agents_by_id) == {"retriever-agent", "general-agent"}
    ret_tools = {getattr(t, "__name__", "") for t in (agents_by_id["retriever-agent"].tools or [])}
    gen_tools = {getattr(t, "__name__", "") for t in (agents_by_id["general-agent"].tools or [])}
    assert ret_tools == {"search_documents", "lookup_document"}
    assert gen_tools == {"calculator", "web_search"}
    assert ret_tools.isdisjoint(gen_tools)

    with TestClient(agent_os.get_app()) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        info = client.get("/info")
        assert info.status_code == 200
        info_data = info.json()
        assert info_data["os_id"] == "lodestar"
        assert info_data["agent_count"] == 2
        assert info_data["workflow_count"] == 1

        agents = client.get("/agents")
        assert agents.status_code == 200
        assert {item["id"] for item in agents.json()} == {"retriever-agent", "general-agent"}

        workflows = client.get("/workflows")
        assert workflows.status_code == 200
        assert [item["id"] for item in workflows.json()] == ["lodestar-coordinator"]

        status = client.get("/api/status")
        assert status.status_code == 200
        status_data = status.json()
        assert status_data["indexed_documents"] >= 7
        assert status_data["indexed_chunks"] > 0
        assert "q4_annual_report_2025.pdf" in status_data["documents"]
        assert "openrouter_api_key" not in status_data


def test_api_ask_all_routes_and_rag_transparency(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings, embedder=FakeEmbedder(), runner=StubAgentRunner())

    with TestClient(app) as client:
        math = client.post("/api/ask", json={"query": "What is 18% of 2,450?"})
        assert math.status_code == 200
        mdata = math.json()
        assert mdata["route"] == "math"
        assert mdata["agents"] == ["general"]
        assert mdata["chunks"] == []
        assert [tc["name"] for tc in mdata["tool_calls"]] == ["calculator"]
        assert "441" in mdata["answer"]

        general = client.post("/api/ask", json={"query": "Hello! Who are you?"})
        assert general.status_code == 200
        gdata = general.json()
        assert gdata["route"] == "general"
        assert gdata["agents"] == ["general"]
        assert gdata["chunks"] == []

        doc = client.post(
            "/api/ask", json={"query": "What does the report say about FY2025 revenue?"}
        )
        assert doc.status_code == 200
        ddata = doc.json()
        assert ddata["route"] == "document"
        assert ddata["agents"] == ["retriever"]
        assert ddata["grounded"] is True
        assert len(ddata["chunks"]) > 0
        assert ddata["chunks"][0]["source"] == "q4_annual_report_2025.pdf"

        hybrid = client.post(
            "/api/ask",
            json={"query": "Take the FY2025 annual revenue in the report and project 12% growth."},
        )
        assert hybrid.status_code == 200
        hdata = hybrid.json()
        assert hdata["route"] == "hybrid"
        assert hdata["agents"] == ["retriever", "general"]
        assert len(hdata["chunks"]) > 0
        assert "53.76" in hdata["answer"]

    entries = [
        json.loads(line) for line in settings.log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(entries) == 4


def test_coordinator_workflow_endpoint_renders_markdown_and_chunks(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings, embedder=FakeEmbedder(), runner=StubAgentRunner())

    with TestClient(app) as client:
        res = client.post(
            "/workflows/lodestar-coordinator/runs",
            data={
                "message": "What does the report say about FY2025 revenue?",
                "stream": "false",
            },
        )
        assert res.status_code == 200
        body = res.json()
        content = str(body.get("content", ""))
        assert "**Agents:** `retriever`" in content
        assert "### Retrieved Chunks" in content
        assert "q4_annual_report_2025.pdf" in content
        assert "### Tool Calls" in content


def test_ui_page_security_headers_and_no_innerhtml(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, ingest=False)
    app = create_app(settings, embedder=FakeEmbedder(), runner=StubAgentRunner())

    with TestClient(app) as client:
        res = client.get("/ui")
        assert res.status_code == 200
        assert "text/html" in res.headers["content-type"]
        assert "Content-Security-Policy" in res.headers
        assert res.headers["X-Content-Type-Options"] == "nosniff"
        assert "Privacy notice" in res.text
        assert "Retrieved Chunks" in res.text
        assert "innerHTML" not in res.text


def test_api_ask_validation_and_error_mapping(tmp_path: Path) -> None:
    # Unindexed DB -> IndexEmptyError maps cleanly to 503.
    settings = _make_settings(tmp_path, ingest=False)
    app = create_app(settings, embedder=FakeEmbedder(), runner=StubAgentRunner())

    with TestClient(app) as client:
        empty = client.post("/api/ask", json={"query": ""})
        assert empty.status_code == 422

        blank = client.post("/api/ask", json={"query": "   "})
        assert blank.status_code == 400

        unindexed = client.post(
            "/api/ask", json={"query": "What does the report say about FY2025 revenue?"}
        )
        assert unindexed.status_code == 503
        assert "lodestar ingest" in unindexed.json()["detail"]

    class FailingRunner(StubAgentRunner):
        def __init__(self, exc: Exception) -> None:
            super().__init__()
            self._exc = exc

        def run_text(self, **kwargs: Any) -> tuple[str, str]:
            raise self._exc

    for exc, expected_code in (
        (BudgetExceededError("daily limit hit"), 429),
        (ModelUnavailableError("upstream 429"), 502),
    ):
        fail_app = create_app(settings, embedder=FakeEmbedder(), runner=FailingRunner(exc))
        with TestClient(fail_app) as client:
            res = client.post("/api/ask", json={"query": "Hello!"})
            assert res.status_code == expected_code
            assert str(exc) in res.json()["detail"]


def test_server_helpers_formatting_and_input_extraction() -> None:
    class _PromptInput(BaseModel):
        query: str

    assert _extract_query(WorkflowExecutionInput(input="  hello  ")) == "hello"
    assert _extract_query(WorkflowExecutionInput(input={"message": " hi "})) == "hi"
    assert _extract_query(WorkflowExecutionInput(input=_PromptInput(query=" calc "))) == "calc"
    assert _error_status(DocumentNotFoundError("missing")) == 404
    assert _error_status(LodestarError("generic")) == 500

    resp = AssistantResponse(
        answer="Result is 42.",
        route=Route.MATH,
        route_reason="pure arithmetic",
        route_source="rule",
        agents=["general"],
        chunks=[],
        tool_calls=[
            ToolCall(name="calculator", arguments={"expression": "6*7"}, latency_ms=1, ok=True),
            ToolCall(
                name="calculator",
                arguments={"expression": "1/0"},
                latency_ms=0,
                ok=False,
                error="division by zero",
            ),
        ],
        model="stub-model",
        model_requests=1,
        grounded=True,
        latency_ms=5,
    )
    md = format_response_markdown(resp)
    assert "Retrieved Chunks: none" in md
    assert "division by zero" in md


@pytest.mark.parametrize("bad_port", [0, 70000])
def test_cli_serve_rejects_invalid_port(bad_port: int) -> None:
    res = CliRunner().invoke(cli_app, ["serve", "--port", str(bad_port)])
    assert res.exit_code != 0
