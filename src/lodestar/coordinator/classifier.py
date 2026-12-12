"""Fallback query classifier, used only when the deterministic rules abstain."""

from __future__ import annotations

import logging

from pydantic import BaseModel, ConfigDict, Field

from lodestar.agents.models import AgentRunner
from lodestar.agents.prompts import CLASSIFIER_SYSTEM_PROMPT
from lodestar.config import Settings
from lodestar.coordinator.rules import RuleRouter
from lodestar.errors import ModelUnavailableError
from lodestar.schemas import Route, RouteDecision

logger = logging.getLogger(__name__)

_ATTEMPTS = 2


class _Verdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    route: Route
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


class LLMClassifier:
    """One validated LLM call, retried once. Degrades to a cheap route instead of `hybrid`."""

    def __init__(
        self,
        runner: AgentRunner,
        settings: Settings,
        rule_router: RuleRouter,
        doc_titles: list[str],
    ) -> None:
        self._runner = runner
        self._settings = settings
        self._rules = rule_router
        self._titles = ", ".join(doc_titles) or "none"

    def classify(self, query: str) -> RouteDecision:
        prompt = f"Indexed documents: {self._titles}\nUser query: {query}"
        failure = "classifier produced no valid output"
        for _ in range(_ATTEMPTS):
            try:
                verdict, _ = self._runner.run_structured(
                    name="classifier",
                    instructions=(CLASSIFIER_SYSTEM_PROMPT,),
                    prompt=prompt,
                    schema=_Verdict,
                )
            except (ModelUnavailableError, ValueError) as exc:
                failure = f"classifier failed: {exc}"
                logger.warning(failure)
                continue
            if verdict.confidence < self._settings.classifier_confidence_min:
                failure = f"low classifier confidence ({verdict.confidence:.2f}): {verdict.reason}"
                break
            return RouteDecision(
                route=verdict.route,
                confidence=verdict.confidence,
                reason=verdict.reason,
                source="llm",
            )
        return self._fallback(query, failure)

    def _fallback(self, query: str, reason: str) -> RouteDecision:
        # Use the softer single-token title hint (reachable even after RuleRouter abstains).
        route = Route.DOCUMENT if self._rules.has_soft_doc_hint(query) else Route.GENERAL
        return RouteDecision(route=route, confidence=0.5, reason=reason, source="fallback")
