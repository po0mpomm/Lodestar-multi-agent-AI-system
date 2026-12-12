"""Unit tests for deterministic RuleRouter and fallback LLMClassifier."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from lodestar.agents.models import AgentRunner, TModel
from lodestar.config import Settings
from lodestar.coordinator.classifier import LLMClassifier
from lodestar.coordinator.rules import RuleRouter
from lodestar.errors import ModelUnavailableError
from lodestar.schemas import Route

_SAMPLE_TITLES = [
    "Q4 Annual Report 2025",
    "Remote Work and Benefits Policy",
    "Product FAQ",
    "Retrieval Engine Architecture Note",
    "Security Incident Response Runbook",
    "Enterprise Customer Onboarding Guide",
    "Engineering Handbook",
]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("hi", Route.GENERAL),
        ("Hello!", Route.GENERAL),
        ("Who are you?", Route.GENERAL),
        ("Hi, what can you do?", Route.GENERAL),
        ("Hello, how are you?", Route.GENERAL),
        ("What is 18% of 2,450?", Route.MATH),
        ("What is 18% of $2,450?", Route.MATH),
        ("What is 18 percent of 2,450?", Route.MATH),
        ("What is 2^10?", Route.MATH),
        ("Calculate (120 + 30) / 5", Route.MATH),
        ("Calculate 15% growth on 200", Route.MATH),
        ("What is 15% decrease on $200?", Route.MATH),
        ("How much is 12 * 8?", Route.MATH),
        ("48 * 1.12", Route.MATH),
        ("Search the web for DuckDB hybrid search", Route.GENERAL),
        ("What does the report say about FY2025 revenue?", Route.DOCUMENT),
        ("According to the policy, how many PTO days do staff get?", Route.DOCUMENT),
        ("What is the uptime SLA in the FAQ?", Route.DOCUMENT),
        ("What percent of revenue was recurring in the report?", Route.DOCUMENT),
        ("What is the projected FY2026 growth range in the report?", Route.DOCUMENT),
        ("What does Remote Work and Benefits say about PTO?", Route.DOCUMENT),
        ("What does our engineering guide say about project timelines?", Route.DOCUMENT),
        ("What does our engineering guide say about 2025 project timelines?", Route.DOCUMENT),
        ("How do I add a new user in the product FAQ?", Route.DOCUMENT),
        ("How do I add a SAML 2.0 user in our onboarding guide?", Route.DOCUMENT),
        ("What does the security policy say about double encryption?", Route.DOCUMENT),
        ("What does the security policy say about AES-256 double encryption?", Route.DOCUMENT),
        ("Take the FY2025 revenue in the report and project 12% growth.", Route.HYBRID),
        ("Double the revenue in the report.", Route.HYBRID),
        ("What is the report on 5+5?", Route.HYBRID),
        ("2025", None),
        ("42?", None),
        ("Compare Python and Rust for backend services.", None),
        ("What was customer retention last year?", None),
        ("What is Japan's monetary policy?", None),
        ("Write a short report on photosynthesis.", None),
        ("Explain foreign policy.", None),
        ("How does a car engine work?", None),
        ("Explain software architecture patterns.", None),
        ("According to the World Bank, what is India's GDP?", None),
        ("How do I delete the file in Linux?", None),
        ("What is the policy of the Federal Reserve?", None),
        ("Explain the guide to the galaxy", None),
        ("Are Lodestar servers online?", None),
        ("What is the historical origin of 10% of 100 as a tithe?", None),
    ],
)
def test_rule_router_precision_and_abstention(query: str, expected: Route | None) -> None:
    router = RuleRouter(doc_titles=_SAMPLE_TITLES)
    decision = router.classify(query)
    if expected is None:
        assert decision is None
    else:
        assert decision is not None
        assert decision.route == expected
        assert decision.source == "rule"


class _ScriptedRunner:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def run_text(
        self,
        *,
        name: str,
        instructions: tuple[str, ...],
        prompt: str,
        tools: list[Callable[..., str]] | None = None,
        temperature: float = 0.0,
    ) -> tuple[str, str]:
        raise NotImplementedError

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
        self.calls += 1
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return schema.model_validate(item), "stub-model"


def test_classifier_retries_low_confidence_and_soft_title_fallback() -> None:
    settings = Settings(classifier_confidence_min=0.6)
    rules = RuleRouter(doc_titles=_SAMPLE_TITLES)

    # 1. Invalid once, valid on retry
    r1 = _ScriptedRunner(
        [ValueError("bad json"), {"route": "document", "confidence": 0.85, "reason": "ok"}]
    )
    d1 = LLMClassifier(r1, settings, rules, _SAMPLE_TITLES).classify("Tell me about retention")
    assert d1.route == Route.DOCUMENT
    assert d1.source == "llm"
    assert r1.calls == 2

    # 2. Low confidence on vague general query falls back to GENERAL
    r2 = _ScriptedRunner([{"route": "hybrid", "confidence": 0.3, "reason": "unsure"}])
    d2 = LLMClassifier(r2, settings, rules, _SAMPLE_TITLES).classify("Something vague")
    assert d2.route == Route.GENERAL
    assert d2.source == "fallback"

    # 3. Exhausted retries on a query that abstained on RuleRouter uses soft title hint -> DOCUMENT
    query = "What are the onboarding sandbox requirements?"
    assert rules.classify(query) is None

    class FailingRunner(AgentRunner):
        def run_text(self, **kwargs: Any) -> tuple[str, str]:
            raise NotImplementedError

        def run_structured(self, **kwargs: Any) -> tuple[Any, str]:
            raise ModelUnavailableError("provider unavailable")

    d3 = LLMClassifier(FailingRunner(), settings, rules, _SAMPLE_TITLES).classify(query)
    assert d3.source == "fallback"
    assert d3.route == Route.DOCUMENT
