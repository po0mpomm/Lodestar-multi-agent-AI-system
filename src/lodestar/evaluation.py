"""End-to-end evaluation over the labelled query set (stubbed offline, or live on OpenRouter)."""

from __future__ import annotations

import json
import math
import re
import statistics
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lodestar.agents.general import GeneralAgent
from lodestar.agents.models import AgentRunner, AgnoRunner
from lodestar.agents.retriever import RetrieverAgent
from lodestar.config import Settings
from lodestar.coordinator.classifier import LLMClassifier
from lodestar.coordinator.coordinator import Coordinator, is_explicit_refusal
from lodestar.coordinator.rules import RuleRouter
from lodestar.ingestion.pipeline import ingest_directory
from lodestar.retrieval.embedder import Embedder, FakeEmbedder, FastEmbedder
from lodestar.retrieval.search import HybridRetriever
from lodestar.retrieval.store import list_document_titles, open_connection
from lodestar.schemas import AssistantResponse
from lodestar.testing import StubAgentRunner
from lodestar.tools.registry import build_general_tools, build_retriever_tools
from lodestar.tools.web_search import MockWebSearch

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = Path("evals/e2e_set.jsonl")
DEFAULT_RESULTS_DIR = Path("evals/results")
DEFAULT_CORPUS = Path("data")

_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_NUMERIC_TOLERANCE = 1e-2
_STUB_THRESHOLD = 0.05  # hash embeddings are not semantic, so the live threshold would reject all


def _mentions_number(text: str, target: float) -> bool:
    return any(
        abs(float(raw.replace(",", "")) - target) < _NUMERIC_TOLERANCE
        for raw in _NUMBER_RE.findall(text)
    )


def _ratio(hits: int, total: int) -> float:
    return round(hits / total, 3) if total else 1.0


@dataclass(slots=True)
class _Tally:
    queries: int = 0
    route_hits: int = 0
    doc_cases: int = 0
    gold_hits: int = 0
    reciprocal_rank_sum: float = 0.0
    unanswerable: int = 0
    refusals: int = 0
    numeric_cases: int = 0
    numeric_hits: int = 0
    substring_cases: int = 0
    substring_hits: int = 0
    grounded_hits: int = 0
    unneeded_retrievals: int = 0
    model_requests: int = 0
    latencies_ms: list[int] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)

    def observe(self, case: dict[str, Any], resp: AssistantResponse) -> None:
        self.queries += 1
        self.model_requests += resp.model_requests
        self.latencies_ms.append(resp.latency_ms)
        self.route_hits += resp.route.value == case["expected_route"]
        self.grounded_hits += int(resp.grounded)

        if case["expected_route"] in ("math", "general"):
            used_doc_tool = any(
                tc.name in ("search_documents", "lookup_document") for tc in resp.tool_calls
            )
            self.unneeded_retrievals += int(used_doc_tool or bool(resp.chunks))

        if source := case.get("expected_source"):
            self.doc_cases += 1
            rank = next((i for i, c in enumerate(resp.chunks, 1) if c.source == source), None)
            if rank is not None:
                self.gold_hits += 1
                self.reciprocal_rank_sum += 1.0 / rank

        if expected_sub := case.get("expected_substring"):
            self.substring_cases += 1
            # Verify the model's actual answer (never pass just because a chunk contained the text).
            self.substring_hits += expected_sub.lower() in resp.answer.lower()

        if case.get("answerable") is False:
            self.unanswerable += 1
            # Require explicit refusal text; empty chunks + hallucinated answer MUST fail.
            self.refusals += int(is_explicit_refusal(resp.answer))

        if (expected := case.get("expected_number")) is not None:
            self.numeric_cases += 1
            self.numeric_hits += _mentions_number(resp.answer, float(expected))

        self.records.append(
            {
                "id": case["id"],
                "route": resp.route.value,
                "route_source": resp.route_source,
                "agents": resp.agents,
                "model": resp.model,
                "grounded": resp.grounded,
                "tool_calls": [tc.name for tc in resp.tool_calls],
                "n_chunks": len(resp.chunks),
                "model_requests": resp.model_requests,
                "latency_ms": resp.latency_ms,
                "answer": resp.answer,
            }
        )

    def summary(self, mode: str) -> dict[str, Any]:
        latencies = sorted(self.latencies_ms)
        report: dict[str, Any] = {
            "mode": mode,
            "total_queries": self.queries,
            "route_accuracy": _ratio(self.route_hits, self.queries),
            "grounded_accuracy": _ratio(self.grounded_hits, self.queries),
            "hit_at_5": _ratio(self.gold_hits, self.doc_cases),
            "mrr": round(self.reciprocal_rank_sum / self.doc_cases, 3) if self.doc_cases else 1.0,
            "refusal_accuracy": (
                None if mode == "stub" else _ratio(self.refusals, self.unanswerable)
            ),
            "numeric_exactness": _ratio(self.numeric_hits, self.numeric_cases),
            "substring_accuracy": _ratio(self.substring_hits, self.substring_cases),
            "unneeded_rag_calls": self.unneeded_retrievals,
            "avg_model_requests": round(self.model_requests / max(1, self.queries), 2),
            "p50_ms": int(statistics.median(latencies)),
            "p95_ms": latencies[max(0, math.ceil(0.95 * len(latencies)) - 1)],
            "records": self.records,
        }
        if mode == "stub":
            report["refusal_note"] = (
                "Semantic refusal is not scored in offline hash-embedding stub mode; "
                "run `lodestar eval --live` or `python evals/tune.py` to measure refusal accuracy."
            )
        return report


def _resolve_repo_path(path: Path) -> Path:
    if path.exists() or path.is_absolute():
        return path
    candidate = _REPO_ROOT / path
    return candidate if candidate.exists() else path


def _build_coordinator(
    settings: Settings,
    embedder: Embedder,
    runner: AgentRunner,
    titles: list[str],
    retriever: HybridRetriever,
) -> Coordinator:
    rules = RuleRouter(doc_titles=titles)
    return Coordinator(
        settings=settings,
        rule_router=rules,
        classifier=LLMClassifier(runner, settings, rules, titles),
        retriever_agent=RetrieverAgent(
            runner, build_retriever_tools(retriever, embedder, settings)
        ),
        general_agent=GeneralAgent(runner, build_general_tools(MockWebSearch())),
    )


def run_e2e_evaluation(
    *,
    live: bool = False,
    dataset: Path = DEFAULT_DATASET,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    corpus: Path = DEFAULT_CORPUS,
) -> dict[str, Any]:
    """Run every labelled query through a fresh index and write the summary to `results_dir`."""
    dataset_path = _resolve_repo_path(dataset)
    corpus_path = _resolve_repo_path(corpus)
    cases = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    live_state_dir = Settings().log_path.parent if live else None

    with tempfile.TemporaryDirectory() as tmp:
        overrides: dict[str, Any] = {
            "db_path": Path(tmp) / "e2e.duckdb",
            "log_path": Path(tmp) / "routing.jsonl",
        }
        if not live:
            overrides["cosine_threshold"] = _STUB_THRESHOLD
        settings = Settings(**overrides)
        embedder: Embedder = (
            FastEmbedder(settings.embedding_model, settings.embedding_dim)
            if live
            else FakeEmbedder()
        )
        runner: AgentRunner = (
            AgnoRunner(settings, persist_budget=True, state_dir=live_state_dir)
            if live
            else StubAgentRunner()
        )

        ingest_directory(corpus_path, settings, embedder)
        with open_connection(settings.db_path, read_only=True, load_fts=False) as con:
            titles = [title for _, _, title in list_document_titles(con)]

        with HybridRetriever(settings, embedder) as retriever:
            coordinator = _build_coordinator(settings, embedder, runner, titles, retriever)
            tally = _Tally()
            for case in cases:
                tally.observe(case, coordinator.run(case["query"]))

    mode = "live" if live else "stub"
    summary = tally.summary(mode)
    out_dir = (
        _REPO_ROOT / results_dir
        if not results_dir.is_absolute() and not results_dir.exists()
        else results_dir
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"e2e_{mode}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
