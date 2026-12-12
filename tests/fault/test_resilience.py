"""Fault-injection tests for budget persistence, retries, failover, circuit breaker, and locks."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from agno.run.base import RunStatus
from pydantic import BaseModel, SecretStr

from lodestar.agents.models import (
    AgnoRunner,
    DailyBudget,
    _is_retryable,
    _quiet_agno_logger,
    extract_json_object,
)
from lodestar.config import Settings
from lodestar.errors import (
    BudgetExceededError,
    ConfigError,
    DatabaseLockError,
    ModelUnavailableError,
)
from lodestar.ledger import use_ledger
from lodestar.retrieval.store import ensure_schema, open_connection


def test_daily_budget_blocks_excess_and_persists_completed_turns(tmp_path: Path) -> None:
    budget = DailyBudget(limit=2)
    budget.consume(1)
    budget.consume(1)
    with pytest.raises(BudgetExceededError):
        budget.consume(1)

    b1 = DailyBudget(limit=2, state_dir=tmp_path)
    b1.consume(1)
    b1.record_extra(2)  # completed multi-turn run recorded without discarding answer
    b2 = DailyBudget(limit=2, state_dir=tmp_path)
    with pytest.raises(BudgetExceededError):
        b2.consume(1)


def test_agno_runner_fails_fast_without_api_key() -> None:
    no_key_runner = AgnoRunner(Settings(openrouter_api_key=SecretStr("")), persist_budget=False)
    with pytest.raises(ConfigError):
        no_key_runner.run_text(name="t", instructions=("hi",), prompt="hi")


def test_agno_runner_retries_falls_back_and_handles_all_models_down() -> None:
    settings = Settings(
        openrouter_api_key=SecretStr("sk-test-key"),
        primary_model="primary:free",
        fallback_model="fallback:free",
        max_retries=1,
        rpm_limit=120,
        daily_budget=10,
    )
    runner = AgnoRunner(settings, persist_budget=False)
    calls: list[str] = []

    class FakeAgnoAgent:
        def __init__(self, *, model: object, **kwargs: object) -> None:
            self._model_id = getattr(model, "id", "unknown")

        def run(self, prompt: str) -> SimpleNamespace:
            calls.append(self._model_id)
            if self._model_id == "primary:free":
                raise RuntimeError("429 rate limit exceeded")
            return SimpleNamespace(content="Recovered via fallback")

    with (
        patch("lodestar.agents.models.Agent", FakeAgnoAgent),
        patch("lodestar.agents.models.time.sleep", return_value=None),
    ):
        text, model_used = runner.run_text(name="test", instructions=("be brief",), prompt="hi")

    assert text == "Recovered via fallback"
    assert model_used == "fallback:free"
    assert calls == ["primary:free", "primary:free", "fallback:free"]

    all_fail_runner = AgnoRunner(
        Settings(
            openrouter_api_key=SecretStr("sk-test-key"),
            primary_model="primary:free",
            fallback_model="fallback:free",
            max_retries=0,
            rpm_limit=120,
        ),
        persist_budget=False,
    )

    class AlwaysFailAgent:
        def __init__(self, **kwargs: object) -> None:
            pass

        def run(self, prompt: str) -> None:
            raise RuntimeError("503 service unavailable")

    with (
        patch("lodestar.agents.models.Agent", AlwaysFailAgent),
        pytest.raises(ModelUnavailableError),
    ):
        all_fail_runner.run_text(name="test", instructions=("be brief",), prompt="hi")


def test_agno_runner_run_status_error_circuit_breaker_and_persistence(tmp_path: Path) -> None:
    settings = Settings(
        openrouter_api_key=SecretStr("sk-or-v1-test1234567890"),
        log_path=tmp_path / "routing.jsonl",
        primary_model="primary:free",
        fallback_model="fallback:free",
        max_retries=1,
        rpm_limit=120,
        daily_budget=2,
    )
    calls: list[str] = []

    class SwallowedErrorAgent:
        def __init__(self, *, model: object, **kwargs: object) -> None:
            self._id = getattr(model, "id", "")

        def run(self, prompt: str) -> SimpleNamespace:
            calls.append(self._id)
            if self._id == "primary:free":
                return SimpleNamespace(
                    status=RunStatus.error, content="Provider returned error", messages=[]
                )
            return SimpleNamespace(status=RunStatus.completed, content="Recovered!", messages=[])

    with (
        patch("lodestar.agents.models.Agent", SwallowedErrorAgent),
        patch("lodestar.agents.models.time.sleep", return_value=None),
    ):
        r1 = AgnoRunner(settings, persist_budget=True)
        text, model_used = r1.run_text(name="g", instructions=("ok",), prompt="q1")
        assert text == "Recovered!"
        assert model_used == "fallback:free"
        # Failed 429s do not charge daily budget; only completed turn charges.
        assert r1._budget.used == 1

        # Fresh runner loads persisted cooldown and skips straight to fallback.
        r2 = AgnoRunner(settings, persist_budget=True)
        r2.run_text(name="g", instructions=("ok",), prompt="q2")
        assert r2._budget.used == 2

    assert calls == ["primary:free", "primary:free", "fallback:free", "fallback:free"]


def test_cooldown_merge_mid_session_refresh_and_state_dir_override(tmp_path: Path) -> None:
    settings = Settings(
        log_path=tmp_path / "routing.jsonl",
        primary_model="primary:free",
        fallback_model="fallback:free",
    )
    r1 = AgnoRunner(settings, persist_budget=True)
    r2 = AgnoRunner(settings, persist_budget=True)
    assert r2._models()[0] == "primary:free"

    r1._set_cooldown("primary:free", time.time() + 300)
    assert r2._models()[0] == "fallback:free"

    r2._set_cooldown("other:free", time.time() + 300)
    disk = json.loads((tmp_path / "model_cooldown.json").read_text(encoding="utf-8"))
    assert set(disk.keys()) == {"primary:free", "other:free"}

    # Explicit state_dir isolates persisted state from ephemeral log_path directories.
    ephemeral_dir = tmp_path / "ephemeral"
    real_dir = tmp_path / "real_logs"
    runner = AgnoRunner(
        Settings(log_path=ephemeral_dir / "routing.jsonl"),
        persist_budget=True,
        state_dir=real_dir,
    )
    runner._set_cooldown("model-x", time.time() + 300)
    runner._budget.record_extra(1)
    assert (real_dir / "model_cooldown.json").exists()
    assert not (ephemeral_dir / "model_cooldown.json").exists()


def test_structured_output_prompt_json_fallback_capability_cache_and_turns() -> None:
    raw = 'Example: {"wrong": true}\nFinal: {"value": 99}'
    assert json.loads(extract_json_object(raw)) == {"value": 99}

    class _Out(BaseModel):
        value: int

    # 1. Primary rejects native schema (ambiguous Provider returned error) -> prompt JSON succeeds
    #    and caches native-schema capability so subsequent calls skip native mode.
    s1 = Settings(
        openrouter_api_key=SecretStr("sk-or-v1-test1234567890"),
        primary_model="nemotron:free",
        fallback_model="",
        max_retries=1,
        rpm_limit=120,
    )
    r1 = AgnoRunner(s1, persist_budget=False)
    seen_native: list[bool] = []

    class NoNativeSchemaAgent:
        def __init__(self, *, output_schema: object = None, **kwargs: object) -> None:
            self._native = output_schema is not None
            seen_native.append(self._native)

        def run(self, prompt: str) -> SimpleNamespace:
            if self._native:
                return SimpleNamespace(
                    status=RunStatus.error, content="Provider returned error", messages=[]
                )
            return SimpleNamespace(status=RunStatus.completed, content='{"value": 7}', messages=[])

    with patch("lodestar.agents.models.Agent", NoNativeSchemaAgent):
        out1, _ = r1.run_structured(name="clf", instructions=("ok",), prompt="q1", schema=_Out)
        out2, _ = r1.run_structured(name="clf", instructions=("ok",), prompt="q2", schema=_Out)
    assert (out1.value, out2.value) == (7, 7)
    assert seen_native == [True, False, False]

    # 2. Transient bad JSON recovers via prompt JSON without blacklisting native schema.
    r2 = AgnoRunner(
        Settings(
            openrouter_api_key=SecretStr("sk-or-v1-test1234567890"),
            primary_model="gemma:free",
            fallback_model="",
            max_retries=0,
            rpm_limit=120,
        ),
        persist_budget=False,
    )
    modes: list[bool] = []
    call_no = 0

    class FlakyJsonAgent:
        def __init__(self, *, output_schema: object = None, **kwargs: object) -> None:
            modes.append(output_schema is not None)

        def run(self, prompt: str) -> SimpleNamespace:
            nonlocal call_no
            call_no += 1
            if call_no == 1:
                return SimpleNamespace(status=RunStatus.completed, content="not json", messages=[])
            return SimpleNamespace(
                status=RunStatus.completed, content=json.dumps({"value": 1}), messages=[]
            )

    with patch("lodestar.agents.models.Agent", FlakyJsonAgent):
        r2.run_structured(name="c", instructions=("ok",), prompt="q1", schema=_Out)
        r2.run_structured(name="c", instructions=("ok",), prompt="q2", schema=_Out)
    assert modes == [True, False, True]
    assert "gemma:free" not in r2._no_native_schema

    # 3. Primary fails completely -> fallback succeeds and counts actual assistant turns.
    r3 = AgnoRunner(
        Settings(
            openrouter_api_key=SecretStr("sk-or-v1-test1234567890"),
            primary_model="primary:free",
            fallback_model="fallback:free",
            max_retries=0,
            rpm_limit=120,
        ),
        persist_budget=False,
    )
    seen_schemas: list[object] = []

    class FallbackTurnAgent:
        def __init__(
            self, *, model: object, output_schema: object = None, **kwargs: object
        ) -> None:
            self._id = getattr(model, "id", "")
            seen_schemas.append(output_schema)

        def run(self, prompt: str) -> SimpleNamespace:
            if self._id == "primary:free":
                raise RuntimeError("400 model error")
            return SimpleNamespace(
                content='Note {"ignored": 1}\n```json\n{"value": 42}\n```',
                messages=[
                    SimpleNamespace(role="user"),
                    SimpleNamespace(role="assistant"),
                    SimpleNamespace(role="tool"),
                    SimpleNamespace(role="assistant"),
                ],
            )

    with patch("lodestar.agents.models.Agent", FallbackTurnAgent), use_ledger() as ledger:
        parsed, model_used = r3.run_structured(
            name="s", instructions=("extract",), prompt="test", schema=_Out
        )
    assert parsed.value == 42
    assert model_used == "fallback:free"
    assert seen_schemas == [_Out, None, _Out]
    assert ledger.model_requests == 4


def test_empty_completion_failover_retryable_filter_quiet_logger_and_db_lock(
    tmp_path: Path,
) -> None:
    runner = AgnoRunner(
        Settings(
            openrouter_api_key=SecretStr("sk-or-v1-test1234567890"),
            primary_model="nemotron:free",
            fallback_model="gemma:free",
            max_retries=0,
            rpm_limit=120,
        ),
        persist_budget=False,
    )

    class EmptyPrimaryAgent:
        def __init__(self, *, model: object, **kwargs: object) -> None:
            self._id = getattr(model, "id", "")

        def run(self, prompt: str) -> SimpleNamespace:
            if self._id == "nemotron:free":
                return SimpleNamespace(status=RunStatus.completed, content="   ", messages=[])
            return SimpleNamespace(
                status=RunStatus.completed, content="Fallback answer!", messages=[]
            )

    with patch("lodestar.agents.models.Agent", EmptyPrimaryAgent):
        text, used_model = runner.run_text(name="gen", instructions=("ok",), prompt="hi")
    assert text == "Fallback answer!"
    assert used_model == "gemma:free"

    assert _is_retryable(ValueError("Input should be <= 1.0 [input_value=500]")) is False
    assert _is_retryable(RuntimeError("HTTP 429 rate-limited upstream")) is True

    agno_logger = logging.getLogger("agno")
    before = agno_logger.disabled
    with _quiet_agno_logger():
        assert agno_logger.disabled is True
        with _quiet_agno_logger():
            assert agno_logger.disabled is True
        assert agno_logger.disabled is True
    assert agno_logger.disabled is before

    db_path = tmp_path / "locked.duckdb"
    with open_connection(db_path, read_only=False) as rw:
        ensure_schema(
            rw,
            embedding_model="m",
            embedding_dim=384,
            chunk_target=400,
            chunk_overlap=60,
        )
        with pytest.raises(DatabaseLockError), open_connection(db_path, read_only=True):
            pass
