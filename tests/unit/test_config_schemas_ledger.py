"""Unit tests for config, schemas, errors, and request ledger."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import ValidationError

from lodestar.config import Settings
from lodestar.ledger import current_ledger, use_ledger
from lodestar.schemas import AssistantResponse, Fact, Handoff, Route, RouteDecision, ToolCall


def test_settings_hides_api_key_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret-value-123")
    settings = Settings()
    assert settings.openrouter_api_key.get_secret_value() == "sk-or-secret-value-123"
    assert "sk-or-secret-value-123" not in repr(settings)


def test_settings_rejects_invalid_chunk_bounds() -> None:
    with pytest.raises(ValidationError):
        Settings(chunk_target_tokens=100, chunk_overlap_tokens=100)
    with pytest.raises(ValidationError):
        Settings(chunk_target_tokens=490, chunk_hard_cap_tokens=480)


def test_schemas_roundtrip_and_frozen() -> None:
    decision = RouteDecision(
        route=Route.HYBRID, confidence=0.92, reason="needs doc revenue + growth", source="llm"
    )
    with pytest.raises(ValidationError):
        decision.confidence = 0.5  # type: ignore[misc]

    handoff = Handoff(
        question="Project 12% growth on FY2025 revenue",
        facts=[
            Fact(
                chunk_id="r:0",
                source="report.pdf",
                statement="FY2025 revenue",
                value=48.0,
                unit="M USD",
            )
        ],
    )
    resp = AssistantResponse(
        answer="53.76M USD",
        route=Route.HYBRID,
        route_reason=decision.reason,
        route_source="llm",
        agents=["retriever", "general"],
        chunks=[],
        tool_calls=[
            ToolCall(name="calculator", arguments={"expression": "48 * 1.12"}, latency_ms=2)
        ],
        model="google/gemma-4-31b-it:free",
        model_requests=4,
        grounded=True,
        latency_ms=120,
    )
    restored = AssistantResponse.model_validate_json(resp.model_dump_json())
    assert restored == resp
    assert Handoff.model_validate_json(handoff.model_dump_json()) == handoff


def test_ledger_thread_isolation() -> None:
    assert current_ledger() is None

    def worker(idx: int) -> tuple[str, int]:
        with use_ledger() as ledger:
            ledger.record_tool_call(ToolCall(name=f"tool_{idx}", arguments={}, latency_ms=idx))
            ledger.record_model_request(idx + 1)
            active = current_ledger()
            assert active is ledger
            return active.tool_calls[0].name, active.model_requests

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(4)))

    assert results == [(f"tool_{i}", i + 1) for i in range(4)]
    assert current_ledger() is None


def test_env_example_documents_all_settings_fields() -> None:
    env_keys = {
        line.split("=", 1)[0].strip()
        for line in Path(".env.example").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#") and "=" in line
    }
    expected_keys = {
        "OPENROUTER_API_KEY" if name == "openrouter_api_key" else f"LODESTAR_{name.upper()}"
        for name in Settings.model_fields
    }
    assert expected_keys <= env_keys
    assert Fact(chunk_id="a:0", source="s", statement="t").value is None
