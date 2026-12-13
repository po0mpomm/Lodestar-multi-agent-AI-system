"""CLI smoke tests (ingest, ask, chat, doctor, eval) and offline evaluation scoring checks."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from lodestar import cli
from lodestar.cli import app
from lodestar.config import Settings
from lodestar.errors import ConfigError
from lodestar.evaluation import _Tally, run_e2e_evaluation
from lodestar.ingestion.loaders import LOADERS
from lodestar.ingestion.pipeline import ingest_directory
from lodestar.retrieval.embedder import FakeEmbedder
from lodestar.schemas import AssistantResponse, RetrievedChunk, Route, ToolCall
from lodestar.testing import StubAgentRunner

runner = CliRunner()


def test_cli_ingest_ask_chat_doctor_and_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "cli.duckdb"
    log_path = tmp_path / "logs" / "routing.jsonl"
    monkeypatch.setenv("LODESTAR_DB_PATH", str(db_path))
    monkeypatch.setenv("LODESTAR_LOG_PATH", str(log_path))
    monkeypatch.setenv("LODESTAR_COSINE_THRESHOLD", "0.05")

    # 1. Doctor before ingest
    doc_empty = runner.invoke(app, ["doctor"])
    assert doc_empty.exit_code == 0
    assert "not ingested yet" in doc_empty.stdout

    # 2. Ingest with FakeEmbedder patched
    with patch("lodestar.cli.FastEmbedder", return_value=FakeEmbedder()):
        ing = runner.invoke(app, ["ingest", "data"])
    assert ing.exit_code == 0
    assert "Ingestion Report" in ing.stdout

    # 3. Doctor after ingest
    doc_ok = runner.invoke(app, ["doctor"])
    assert doc_ok.exit_code == 0
    assert "FTS Index Timestamp" in doc_ok.stdout

    # 4. Ask math + document routes and interactive chat with StubAgentRunner
    with (
        patch("lodestar.cli.AgnoRunner", return_value=StubAgentRunner()),
        patch("lodestar.cli.FastEmbedder", return_value=FakeEmbedder()),
    ):
        ask_math = runner.invoke(app, ["ask", "What is 18% of 2,450?", "--trace"])
        ask_doc = runner.invoke(app, ["ask", "What does the report say about FY2025 revenue?"])
        chat_res = runner.invoke(
            app,
            ["chat"],
            input="/trace\nWhat is 18% of 2,450?\n/exit\n",
        )
    assert ask_math.exit_code == 0
    assert "441" in ask_math.stdout
    assert "Tool Calls Trace" in ask_math.stdout
    assert ask_doc.exit_code == 0
    assert "Retrieved Chunks" in ask_doc.stdout
    assert chat_res.exit_code == 0
    assert "Trace enabled." in chat_res.stdout

    # 5. Eval error handling renders clean panel (exit code 1)
    with patch("lodestar.cli.run_e2e_evaluation", side_effect=ConfigError("missing key")):
        eval_err = runner.invoke(app, ["eval", "--live"])
    assert eval_err.exit_code == 1
    assert "missing key" in eval_err.stdout

    # 6. Serve command delegates host/port cleanly and surfaces ConfigError
    with patch("lodestar.cli.serve_agent_os") as mock_serve:
        serve_ok = runner.invoke(app, ["serve", "--host", "127.0.0.1", "--port", "7788"])
    assert serve_ok.exit_code == 0
    assert "http://127.0.0.1:7788/ui" in serve_ok.stdout
    mock_serve.assert_called_once()

    with patch("lodestar.cli.serve_agent_os", side_effect=ConfigError("install ui extra")):
        serve_err = runner.invoke(app, ["serve"])
    assert serve_err.exit_code == 1
    assert "install ui extra" in serve_err.stdout


def test_cli_escapes_rich_markup_and_handles_invalid_env() -> None:
    buf = io.StringIO()
    orig = cli.console
    cli.console = Console(file=buf, force_terminal=False)
    try:
        resp = AssistantResponse(
            answer="Bracketed [/bold] [red]text[/red]",
            route=Route.GENERAL,
            route_reason="classifier saw [/bold] tag",
            route_source="llm",
            agents=["general"],
            chunks=[],
            tool_calls=[
                ToolCall(name="calculator", arguments={"expression": "[/yellow]"}, latency_ms=1)
            ],
            model="m",
            model_requests=1,
            grounded=True,
            latency_ms=5,
        )
        cli.render_response(resp, trace=True)
        assert "Bracketed [/bold]" in buf.getvalue()
    finally:
        cli.console = orig

    res = runner.invoke(app, ["doctor"], env={"LODESTAR_COSINE_THRESHOLD": "bad_float"})
    assert res.exit_code == 1
    assert "Config Error" in res.stdout


def test_e2e_eval_stub_and_scoring_integrity(tmp_path: Path) -> None:
    summary = run_e2e_evaluation(live=False, results_dir=tmp_path)
    assert summary["route_accuracy"] == 1.0
    assert summary["unneeded_rag_calls"] == 0
    assert summary["hit_at_5"] >= 0.9
    assert summary["numeric_exactness"] == 1.0
    assert summary["substring_accuracy"] >= 0.9
    assert summary["refusal_accuracy"] is None
    assert "refusal_note" in summary
    assert (tmp_path / "e2e_stub.json").exists()

    expected_docs = sum(
        1 for p in Path("data").rglob("*") if p.is_file() and p.suffix.lower() in LOADERS
    )
    settings = Settings(db_path=tmp_path / "sanity.duckdb")
    report = ingest_directory(Path("data"), settings, FakeEmbedder())
    assert report.added >= 7
    assert report.added + report.skipped == expected_docs

    # Verify substring scoring checks `answer` only and refusal scoring rejects hallucinations.
    tally = _Tally()
    chunk = RetrievedChunk(
        chunk_id="a1b2c3d4e5f6:0",
        doc_id="a1b2c3d4e5f6",
        source="q4_annual_report_2025.pdf",
        locator="page 1",
        text="Total revenue was 48.0 million.",
        cosine_score=0.8,
        rrf_score=0.03,
    )
    tally.observe(
        {
            "id": "doc_1",
            "expected_route": "document",
            "expected_source": "q4_annual_report_2025.pdf",
            "expected_substring": "48.0",
        },
        AssistantResponse(
            answer="Completely wrong answer.",
            route=Route.DOCUMENT,
            route_reason="r",
            route_source="rule",
            agents=["retriever"],
            chunks=[chunk],
            tool_calls=[],
            model="m",
            model_requests=1,
            grounded=False,
            latency_ms=10,
        ),
    )
    tally.observe(
        {"id": "ref_1", "expected_route": "document", "answerable": False},
        AssistantResponse(
            answer="The CEO makes $5,000,000.",
            route=Route.DOCUMENT,
            route_reason="r",
            route_source="rule",
            agents=["retriever"],
            chunks=[],
            tool_calls=[],
            model="m",
            model_requests=1,
            grounded=False,
            latency_ms=100,
        ),
    )
    audit = tally.summary("check")
    assert audit["substring_accuracy"] == 0.0
    assert audit["refusal_accuracy"] == 0.0
    assert audit["p95_ms"] == 100
