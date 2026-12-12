"""Integration tests for Coordinator routing, hand-off isolation, grounding, and error handling."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest

from lodestar.agents.general import GeneralAgent
from lodestar.agents.models import AgentRunner, TModel
from lodestar.agents.retriever import RetrieverAgent, _first_metric_number
from lodestar.config import Settings
from lodestar.coordinator.classifier import LLMClassifier
from lodestar.coordinator.coordinator import Coordinator, _check_citations
from lodestar.coordinator.rules import RuleRouter
from lodestar.errors import IndexEmptyError, ModelUnavailableError, ToolInputError
from lodestar.ingestion.pipeline import ingest_directory
from lodestar.ledger import RequestLedger, use_ledger
from lodestar.retrieval.embedder import FakeEmbedder
from lodestar.retrieval.search import HybridRetriever
from lodestar.retrieval.store import ensure_schema, open_connection
from lodestar.schemas import Handoff, Route, ToolCall
from lodestar.testing import StubAgentRunner
from lodestar.tools.registry import build_general_tools, build_retriever_tools
from lodestar.tools.web_search import MockWebSearch


def _build_coordinator(tmp_path: Path) -> tuple[Coordinator, StubAgentRunner, Settings]:
    settings = Settings(
        db_path=tmp_path / "coord.duckdb",
        log_path=tmp_path / "logs" / "routing.jsonl",
        cosine_threshold=0.05,
    )
    embedder = FakeEmbedder()
    ingest_directory(Path("data"), settings, embedder)

    runner = StubAgentRunner()
    retriever = HybridRetriever(settings, embedder)
    titles = ["Annual Performance Report", "Remote Work Policy"]
    rules = RuleRouter(doc_titles=titles)
    coordinator = Coordinator(
        settings=settings,
        rule_router=rules,
        classifier=LLMClassifier(runner, settings, rules, titles),
        retriever_agent=RetrieverAgent(
            runner, build_retriever_tools(retriever, embedder, settings)
        ),
        general_agent=GeneralAgent(runner, build_general_tools(MockWebSearch())),
    )
    return coordinator, runner, settings


def test_coordinator_routes_and_handoff_isolation(tmp_path: Path) -> None:
    coordinator, runner, settings = _build_coordinator(tmp_path)

    math = coordinator.run("What is 18% of 2,450?")
    assert math.route == Route.MATH
    assert math.agents == ["general"]
    assert math.chunks == []
    assert [tc.name for tc in math.tool_calls] == ["calculator"]
    assert "441" in math.answer

    general = coordinator.run("Hello!")
    assert general.route == Route.GENERAL
    assert general.chunks == []
    assert general.tool_calls == []

    document = coordinator.run("What does the report say about FY2025 revenue?")
    assert document.route == Route.DOCUMENT
    assert document.agents == ["retriever"]
    assert document.chunks
    assert "[deadbeef1234:9]" not in document.answer
    assert document.grounded is True

    hybrid = coordinator.run("Take the FY2025 revenue in the report and project 12% growth.")
    assert hybrid.route == Route.HYBRID
    assert hybrid.agents == ["retriever", "general"]
    assert hybrid.chunks
    assert "53.76" in hybrid.answer
    handoff_prompt = next(p for name, p in runner.prompts_seen if name == "general_hybrid")
    assert json.loads(handoff_prompt)["facts"][0]["value"] == 48.0

    entries = [
        json.loads(line) for line in settings.log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(entries) == 4
    assert all("request_id" in e and "route" in e and "grounded" in e for e in entries)


def test_coordinator_grounding_guards_and_empty_evidence_refusal(tmp_path: Path) -> None:
    # Empty chunks + hallucinated answer -> ungrounded; explicit refusal -> grounded.
    led = RequestLedger()
    led.record_tool_call(
        ToolCall(name="search_documents", arguments={"query": "ceo"}, latency_ms=2, ok=True)
    )
    _, grounded_halluc = _check_citations(
        "The CEO earns $5,000,000 annually.", led, refusal_is_grounded=True
    )
    _, grounded_refusal = _check_citations(
        "The indexed documents do not cover the CEO salary.", led, refusal_is_grounded=True
    )
    assert grounded_halluc is False
    assert grounded_refusal is True

    settings = Settings(
        db_path=tmp_path / "g.duckdb",
        log_path=tmp_path / "logs" / "routing.jsonl",
        cosine_threshold=0.05,
    )
    embedder = FakeEmbedder()
    ingest_directory(Path("data"), settings, embedder)
    retriever = HybridRetriever(settings, embedder)
    ret_tools = build_retriever_tools(retriever, embedder, settings)
    gen_tools = build_general_tools(MockWebSearch())
    rules = RuleRouter(doc_titles=["Annual Performance Report"])

    class GroundingRunner:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.general_called = False

        def run_text(
            self,
            *,
            name: str,
            instructions: tuple[str, ...],
            prompt: str,
            tools: list[Callable[..., str]] | None = None,
            temperature: float = 0.0,
        ) -> tuple[str, str]:
            if name in ("general", "general_hybrid"):
                self.general_called = True
            if self.mode == "skip_tool":
                return "Hallucinated revenue is $999M.", "stub"
            if self.mode == "honest_refusal" and tools:
                tools[0](prompt, 3)
                return "The indexed documents do not cover the CEO salary.", "stub"
            return "ok", "stub"

        def run_structured(
            self,
            *,
            name: str,
            instructions: tuple[str, ...],
            prompt: str,
            schema: type[TModel],
            tools: list[Callable[..., str]] | None = None,
            temperature: float = 0.0,
        ) -> tuple[TModel, str]:
            return schema.model_validate(Handoff(question=prompt, facts=[]).model_dump()), "stub"

    def make_coord(mode: str) -> tuple[Coordinator, GroundingRunner]:
        r = GroundingRunner(mode)
        c = Coordinator(
            settings=settings,
            rule_router=rules,
            classifier=LLMClassifier(r, settings, rules, ["Annual Performance Report"]),
            retriever_agent=RetrieverAgent(r, ret_tools),
            general_agent=GeneralAgent(r, gen_tools),
        )
        return c, r

    c1, _ = make_coord("skip_tool")
    assert c1.run("What does the report say about revenue?").grounded is False

    c2, _ = make_coord("honest_refusal")
    assert c2.run("According to the report, what is the CEO salary?").grounded is True

    c3, r3 = make_coord("empty_hybrid")
    with patch.object(
        RetrieverAgent,
        "extract_handoff",
        return_value=(Handoff(question="q", facts=[]), "stub"),
    ):
        resp3 = c3.run("Take the CEO salary in the report and project 10% growth.")
    assert resp3.grounded is True
    assert resp3.agents == ["retriever"]
    assert r3.general_called is False
    assert "do not cover" in resp3.answer.lower()


def test_hybrid_truthful_refusal_and_retriever_handoff_fallbacks(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "q4_annual_report_2025.txt").write_text(
        "Q4 Annual Report 2025. Total annual revenue reached $48.0 million USD.",
        encoding="utf-8",
    )
    settings = Settings(
        db_path=tmp_path / "ret.duckdb",
        log_path=tmp_path / "routing.jsonl",
        cosine_threshold=-1.0,
    )
    emb = FakeEmbedder()
    ingest_directory(docs, settings, emb)

    # 1. Clean LLM refusal (facts=[]) on hybrid query skips GeneralAgent and never scrapes regex.
    class RefusingHybridRunner(AgentRunner):
        def run_text(self, **kwargs: object) -> tuple[str, str]:
            raise AssertionError("GeneralAgent must not run after clean Retriever refusal")

        def run_structured(
            self,
            *,
            name: str,
            instructions: tuple[str, ...],
            prompt: str,
            schema: type[TModel],
            tools: list[Callable[..., str]] | None = None,
            temperature: float = 0.0,
        ) -> tuple[TModel, str]:
            if tools:
                next(t for t in tools if t.__name__ == "search_documents")(prompt, 5)
            return schema.model_validate({"question": prompt, "facts": []}), "refusal-model"

    with HybridRetriever(settings, emb) as ret:
        runner = RefusingHybridRunner()
        rules = RuleRouter(["Q4 Annual Report 2025"])
        coord = Coordinator(
            settings=settings,
            rule_router=rules,
            classifier=LLMClassifier(runner, settings, rules, ["Q4 Annual Report 2025"]),
            retriever_agent=RetrieverAgent(runner, build_retriever_tools(ret, emb, settings)),
            general_agent=GeneralAgent(runner, build_general_tools(MockWebSearch())),
        )
        resp = coord.run("Take the CEO salary in the report and add 10%.")
    assert resp.route == Route.HYBRID
    assert resp.agents == ["retriever"]
    assert resp.model == "refusal-model"
    assert resp.grounded is True

    # 2. One-shot structured failure -> two-step tool-free extraction with verified chunk ID.
    retriever = HybridRetriever(settings, emb)
    tools = build_retriever_tools(retriever, emb, settings)

    class TwoStepRunner:
        def run_text(self, **kwargs: object) -> tuple[str, str]:
            return "text", "stub"

        def run_structured(
            self,
            *,
            name: str,
            instructions: tuple[str, ...],
            prompt: str,
            schema: type[TModel],
            tools: list[Callable[..., str]] | None = None,
            temperature: float = 0.0,
        ) -> tuple[TModel, str]:
            if name == "retriever_handoff":
                raise ModelUnavailableError("tools + response_format unsupported")
            assert tools is None
            assert "<document_evidence" in prompt
            marker = 'chunk_ids="'
            start = prompt.index(marker) + len(marker)
            real_cid = prompt[start : prompt.index('"', start)].split(",", maxsplit=1)[0].strip()
            return (
                schema.model_validate(
                    {
                        "question": "q",
                        "facts": [
                            {
                                "chunk_id": real_cid,
                                "source": "q4_annual_report_2025.txt",
                                "statement": "FY2025 revenue 48.0M",
                                "value": 48.0,
                            }
                        ],
                    }
                ),
                "two-step-model",
            )

    with use_ledger() as ledger:
        handoff, model = RetrieverAgent(TwoStepRunner(), tools).extract_handoff("FY2025 revenue")
        assert model == "two-step-model"
        assert handoff.facts[0].value == 48.0
        assert len(ledger.ordered_chunks()) >= 1

    # 3. Both LLM passes fail -> deterministic fallback extracts metric number.
    class AlwaysFailStructured:
        def run_text(self, **kwargs: object) -> tuple[str, str]:
            return "", "stub"

        def run_structured(self, **kwargs: object) -> tuple[object, str]:
            raise ModelUnavailableError("down")

    with use_ledger():
        fb_handoff, fb_model = RetrieverAgent(
            AlwaysFailStructured(),  # type: ignore[arg-type]
            tools,
        ).extract_handoff("FY2025 revenue")
        assert fb_model == "deterministic-fallback"
        assert fb_handoff.facts[0].value == 48.0

    # 4. Metric number extractor skips pages, sections, years, quarter tags, and ISO codes.
    assert _first_metric_number("Page 1: FY2025 revenue reached 48.0 million.") == pytest.approx(
        48.0
    )
    assert _first_metric_number("Q3-2025 operating margin was 18.0%.") == pytest.approx(18.0)
    assert _first_metric_number("ISO-27001 compliance achieved. Revenue was $48.0M.") == 48.0
    assert _first_metric_number("Section 1.2: Q4 Annual Report 2025 revenue was 48.0.") == 48.0


def test_coordinator_fatal_db_errors_and_blank_query_guard(tmp_path: Path) -> None:
    emb = FakeEmbedder()
    rules = RuleRouter([])
    stub = StubAgentRunner()

    # 1. Missing DB raises IndexEmptyError immediately (0 LLM calls) on hybrid & document routes.
    missing_settings = Settings(db_path=tmp_path / "missing.duckdb", log_path=tmp_path / "l.jsonl")
    ret = HybridRetriever(missing_settings, emb)
    coord = Coordinator(
        settings=missing_settings,
        rule_router=rules,
        classifier=LLMClassifier(stub, missing_settings, rules, []),
        retriever_agent=RetrieverAgent(stub, build_retriever_tools(ret, emb, missing_settings)),
        general_agent=GeneralAgent(stub, build_general_tools(MockWebSearch())),
    )
    with pytest.raises(ToolInputError):
        coord.run("   ")
    assert stub.prompts_seen == []

    with pytest.raises(IndexEmptyError):
        coord.run("Take the FY2025 revenue in the report and project 12% growth.")

    # 2. Existing DB with 0 chunks re-raises IndexEmptyError even when runner swallows tool errors.
    empty_db = tmp_path / "empty_tables.duckdb"
    with open_connection(empty_db, read_only=False) as con:
        ensure_schema(
            con,
            embedding_model="m",
            embedding_dim=384,
            chunk_target=400,
            chunk_overlap=60,
        )
    empty_settings = Settings(db_path=empty_db, log_path=tmp_path / "l2.jsonl")
    ret2 = HybridRetriever(empty_settings, emb)

    class SwallowingRunner(StubAgentRunner):
        def run_text(self, *, name, instructions, prompt, tools=None, temperature=0.0):  # type: ignore[override]
            if name == "retriever" and tools:
                try:
                    tools[0](prompt, 5)
                except Exception as exc:
                    return f"Swallowed: {exc}", "swallow-model"
            return "ok", "swallow-model"

    sw_runner = SwallowingRunner()
    coord2 = Coordinator(
        settings=empty_settings,
        rule_router=rules,
        classifier=LLMClassifier(sw_runner, empty_settings, rules, []),
        retriever_agent=RetrieverAgent(sw_runner, build_retriever_tools(ret2, emb, empty_settings)),
        general_agent=GeneralAgent(sw_runner, build_general_tools(MockWebSearch())),
    )
    with pytest.raises(IndexEmptyError):
        coord2.run("What does the report say about FY2025 revenue?")
