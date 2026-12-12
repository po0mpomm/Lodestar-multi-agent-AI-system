"""Coordinator: pick a route, run the right specialist(s), and assemble a traceable response."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

from lodestar.agents.general import GeneralAgent
from lodestar.agents.retriever import RetrieverAgent
from lodestar.config import Settings
from lodestar.coordinator.classifier import LLMClassifier
from lodestar.coordinator.rules import RuleRouter
from lodestar.errors import IndexEmptyError, ToolInputError
from lodestar.ledger import RequestLedger, use_ledger
from lodestar.retrieval.context import strip_invalid_citations
from lodestar.routing_log import append_routing_log
from lodestar.schemas import AssistantResponse, Route, RouteDecision

_NOT_COVERED = "The indexed documents do not cover the values needed to answer this question."
_DOC_TOOLS = frozenset({"search_documents", "lookup_document"})
REFUSAL_PHRASES: tuple[str, ...] = (
    "do not cover",
    "don't cover",
    "not covered",
    "no evidence",
    "does not mention",
    "not mentioned in the",
    "do not contain",
    "don't contain",
    "do not appear to contain",
    "no relevant",
)


@dataclass(frozen=True, slots=True)
class _Outcome:
    answer: str
    agents: list[str]
    model: str
    grounded: bool


class Coordinator:
    """Routes each query: rules first, classifier only on abstention, then dispatch."""

    def __init__(
        self,
        *,
        settings: Settings,
        rule_router: RuleRouter,
        classifier: LLMClassifier,
        retriever_agent: RetrieverAgent,
        general_agent: GeneralAgent,
    ) -> None:
        self._settings = settings
        self._rules = rule_router
        self._classifier = classifier
        self._retriever = retriever_agent
        self._general = general_agent

    def route(self, query: str) -> RouteDecision:
        return self._rules.classify(query) or self._classifier.classify(query)

    def run(self, query: str) -> AssistantResponse:
        started = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        decision: RouteDecision | None = None
        outcome: _Outcome | None = None
        error: str | None = None

        def elapsed_ms() -> int:
            return int((time.perf_counter() - started) * 1000)

        with use_ledger() as ledger:
            try:
                if not query.strip():
                    raise ToolInputError("Query cannot be empty.")
                decision = self.route(query)
                outcome = self._dispatch(decision.route, query, ledger)
                return AssistantResponse(
                    answer=outcome.answer,
                    route=decision.route,
                    route_reason=decision.reason,
                    route_source=decision.source,
                    agents=outcome.agents,
                    chunks=ledger.ordered_chunks(),
                    tool_calls=list(ledger.tool_calls),
                    model=outcome.model,
                    model_requests=ledger.model_requests,
                    grounded=outcome.grounded,
                    latency_ms=elapsed_ms(),
                )
            except Exception as exc:
                error = str(exc)
                raise
            finally:
                self._log(request_id, decision, outcome, ledger, elapsed_ms(), error)

    def _ensure_index_exists(self) -> None:
        if not self._settings.db_path.exists():
            raise IndexEmptyError(
                f"Knowledge base '{self._settings.db_path}' does not exist yet. "
                "Run `lodestar ingest data/` first."
            )

    def _dispatch(self, route: Route, query: str, ledger: RequestLedger) -> _Outcome:
        if route in (Route.MATH, Route.GENERAL):
            answer, model = self._general.answer(query)
            return _Outcome(answer, ["general"], model, grounded=True)
        self._ensure_index_exists()
        if route is Route.DOCUMENT:
            raw, model = self._retriever.answer(query)
            if ledger.fatal_error is not None:
                raise ledger.fatal_error
            answer, grounded = _check_citations(raw, ledger, refusal_is_grounded=True)
            return _Outcome(answer, ["retriever"], model, grounded)
        return self._run_hybrid(query, ledger)

    def _run_hybrid(self, query: str, ledger: RequestLedger) -> _Outcome:
        handoff, model = self._retriever.extract_handoff(query)
        if ledger.fatal_error is not None:
            raise ledger.fatal_error
        if not handoff.facts:
            return _Outcome(_NOT_COVERED, ["retriever"], model, grounded=True)
        raw, model = self._general.answer_from_handoff(handoff)
        answer, grounded = _check_citations(raw, ledger, refusal_is_grounded=False)
        return _Outcome(answer, ["retriever", "general"], model, grounded)

    def _log(
        self,
        request_id: str,
        decision: RouteDecision | None,
        outcome: _Outcome | None,
        ledger: RequestLedger,
        latency_ms: int,
        error: str | None,
    ) -> None:
        chunks = ledger.ordered_chunks()
        append_routing_log(
            self._settings.log_path,
            {
                "request_id": request_id,
                "route": decision.route.value if decision else None,
                "route_reason": decision.reason if decision else None,
                "route_source": decision.source if decision else None,
                "agents": outcome.agents if outcome else [],
                "tool_calls": [
                    {"name": tc.name, "ok": tc.ok, "latency_ms": tc.latency_ms}
                    for tc in ledger.tool_calls
                ],
                "chunk_ids": [c.chunk_id for c in chunks],
                "chunk_scores": [c.cosine_score for c in chunks],
                "model": outcome.model if outcome else self._settings.primary_model,
                "model_requests": ledger.model_requests,
                "grounded": outcome.grounded if outcome else False,
                "latency_ms": latency_ms,
                "error": error,
            },
        )


def is_explicit_refusal(answer: str) -> bool:
    low = answer.lower()
    return any(phrase in low for phrase in REFUSAL_PHRASES)


def _check_citations(
    raw_answer: str, ledger: RequestLedger, *, refusal_is_grounded: bool
) -> tuple[str, bool]:
    """Strip citations to unknown chunks and verify that retrieval actually grounded the answer."""
    valid_ids = {c.chunk_id for c in ledger.ordered_chunks()}
    answer, cited = strip_invalid_citations(raw_answer, valid_ids)
    doc_tool_ran = any(tc.name in _DOC_TOOLS and tc.ok for tc in ledger.tool_calls)
    if not doc_tool_ran:
        return answer, False
    if not valid_ids:
        return answer, refusal_is_grounded and is_explicit_refusal(answer)
    return answer, cited or (refusal_is_grounded and is_explicit_refusal(answer))
