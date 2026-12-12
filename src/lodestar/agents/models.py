"""Resilient OpenRouter runner on top of Agno: rate limit, budget, retries, model fallback."""

from __future__ import annotations

import json
import logging
import os
import random
import re
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, TypeVar

from agno.agent import Agent
from agno.models.openrouter import OpenRouter
from agno.run.base import RunStatus
from filelock import FileLock
from pydantic import BaseModel, ValidationError

from lodestar.config import Settings
from lodestar.errors import BudgetExceededError, ConfigError, ModelUnavailableError
from lodestar.ledger import current_ledger

TModel = TypeVar("TModel", bound=BaseModel)
ToolFn = Callable[..., str]

_RETRYABLE_PHRASES = (
    "rate limit",
    "rate-limited",
    "provider returned error",
    "upstream",
    "timeout",
    "timed out",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "internal server error",
)
_RETRYABLE_HTTP_RE = re.compile(r"\b(?:429|500|502|503|504)\b")
_NON_RETRYABLE_TYPES = (ValueError, TypeError, KeyError, json.JSONDecodeError, ValidationError)
_BACKOFF_BASE_S = 1.5
_BACKOFF_CAP_S = 6.0
_COOLDOWN_S = 300.0


@dataclass(slots=True)
class _QuietLogState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    depth: int = 0
    prev_disabled: bool = False


_AGNO_QUIET = _QuietLogState()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            os.replace(tmp_name, path)
        except OSError:
            Path(tmp_name).unlink(missing_ok=True)
    except OSError:
        pass


@contextmanager
def _state_lock(path: Path | None) -> Iterator[None]:
    """Cross-process advisory lock around local JSON state files."""
    if path is None:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{path}.lock", timeout=5.0):
        yield


@contextmanager
def _quiet_agno_logger() -> Iterator[None]:
    """Thread-safe ref-counted suppression of Agno stdout spam during handled retries/failover."""
    agno_logger = logging.getLogger("agno")
    with _AGNO_QUIET.lock:
        if _AGNO_QUIET.depth == 0:
            _AGNO_QUIET.prev_disabled = agno_logger.disabled
            agno_logger.disabled = True
        _AGNO_QUIET.depth += 1
    try:
        yield
    finally:
        with _AGNO_QUIET.lock:
            _AGNO_QUIET.depth -= 1
            if _AGNO_QUIET.depth == 0:
                agno_logger.disabled = _AGNO_QUIET.prev_disabled


def read_daily_budget_used(state_dir: Path) -> int:
    """Read today's persisted completed LLM request count from `state_dir`."""
    path = state_dir / f"budget_{datetime.now(UTC).strftime('%Y-%m-%d')}.json"
    if not path.exists():
        return 0
    with _state_lock(path):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return max(0, int(data.get("used", 0)))
        except (OSError, ValueError):
            return 0


def read_active_cooldowns(state_dir: Path) -> dict[str, float]:
    """Return remaining cooldown seconds for any currently cooled-down models."""
    path = state_dir / "model_cooldown.json"
    if not path.exists():
        return {}
    with _state_lock(path):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            now = time.time()
            return {str(k): round(float(v) - now, 1) for k, v in raw.items() if float(v) > now}
        except (OSError, ValueError, AttributeError):
            return {}


class TokenBucket:
    """Thread-safe token bucket that keeps us under the provider's requests-per-minute cap."""

    def __init__(self, rpm: int) -> None:
        self._capacity = float(max(1, rpm))
        self._rate = self._capacity / 60.0
        self._tokens = self._capacity
        self._updated = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while (wait_s := self._take()) > 0:
            time.sleep(min(wait_s, 1.0))

    def _take(self) -> float:
        """Consume a token and return 0, or return how long until one is available."""
        with self._lock:
            now = time.monotonic()
            self._tokens = min(self._capacity, self._tokens + (now - self._updated) * self._rate)
            self._updated = now
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return 0.0
            return (1.0 - self._tokens) / self._rate


@dataclass(slots=True)
class DailyBudget:
    """Hard cap on successful model requests per day; optionally persisted across CLI runs."""

    limit: int
    state_dir: Path | None = None
    used: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def _today_file(self) -> Path | None:
        if self.state_dir is None:
            return None
        return self.state_dir / f"budget_{datetime.now(UTC).strftime('%Y-%m-%d')}.json"

    def _load_persisted(self) -> int:
        path = self._today_file()
        if path is None or not path.exists():
            return self.used
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return max(self.used, int(data.get("used", 0)))
        except (OSError, ValueError):
            return self.used

    def _save_persisted(self, count: int) -> None:
        if (path := self._today_file()) is not None:
            _atomic_write_json(path, {"used": count})

    def check(self, needed: int = 1) -> None:
        """Verify at least `needed` requests remain before calling the provider."""
        if self.limit <= 0 or needed <= 0:
            return
        with self._lock, _state_lock(self._today_file()):
            current = self._load_persisted()
            if current + needed > self.limit:
                raise BudgetExceededError(
                    f"Daily LLM request budget ({self.limit}) reached. "
                    "Increase LODESTAR_DAILY_BUDGET or wait for reset."
                )

    def consume(self, count: int = 1) -> None:
        """Reserve `count` requests atomically; raises if cap would be exceeded."""
        if self.limit <= 0 or count <= 0:
            return
        with self._lock, _state_lock(self._today_file()):
            current = self._load_persisted()
            if current + count > self.limit:
                raise BudgetExceededError(
                    f"Daily LLM request budget ({self.limit}) reached. "
                    "Increase LODESTAR_DAILY_BUDGET or wait for reset."
                )
            self.used = current + count
            self._save_persisted(self.used)

    def record_extra(self, count: int) -> None:
        """Record actual turns from a completed run without discarding its answer."""
        if self.limit <= 0 or count <= 0:
            return
        with self._lock, _state_lock(self._today_file()):
            self.used = self._load_persisted() + count
            self._save_persisted(self.used)


class AgentRunner(Protocol):
    """Seam between agents/classifier and the LLM runtime, so tests can inject a stub."""

    def run_text(
        self,
        *,
        name: str,
        instructions: tuple[str, ...],
        prompt: str,
        tools: list[ToolFn] | None = None,
        temperature: float = 0.0,
    ) -> tuple[str, str]:
        """Return (answer text, id of the model that produced it)."""
        ...

    def run_structured(
        self,
        *,
        name: str,
        instructions: tuple[str, ...],
        prompt: str,
        schema: type[TModel],
        tools: list[ToolFn] | None = None,
        temperature: float = 0.0,
    ) -> tuple[TModel, str]:
        """Return (validated `schema` instance, id of the model that produced it)."""
        ...


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, _NON_RETRYABLE_TYPES):
        return False
    message = str(exc).lower()
    return bool(_RETRYABLE_HTTP_RE.search(message)) or any(
        phrase in message for phrase in _RETRYABLE_PHRASES
    )


def _is_ambiguous_provider_error(exc: Exception) -> bool:
    """True when Agno returns generic 'Provider returned error' without a clear 429/5xx signal."""
    if isinstance(exc, _NON_RETRYABLE_TYPES):
        return False
    message = str(exc).lower()
    if "provider returned error" not in message:
        return False
    clear_transient = ("rate limit", "rate-limited", "timeout", "timed out", "service unavailable")
    return not _RETRYABLE_HTTP_RE.search(message) and not any(m in message for m in clear_transient)


def _backoff_s(attempt: int) -> float:
    return min(_BACKOFF_CAP_S, _BACKOFF_BASE_S * 2.0**attempt) + random.uniform(0.0, 0.25)


def _run_error_detail(run_output: Any) -> str | None:
    """Agno 3.x returns RunOutput(status=RunStatus.error) instead of raising; detect it."""
    status = getattr(run_output, "status", None)
    error_cause = getattr(run_output, "error_cause", None)
    if (
        status == RunStatus.error
        or str(status).upper() in ("ERROR", "RUNSTATUS.ERROR")
        or error_cause is not None
    ):
        detail = error_cause or getattr(run_output, "content", None) or "Provider returned error"
        return str(detail)
    return None


def _assistant_turns(run_output: Any) -> int:
    """Model requests actually made: one per assistant message, at least one."""
    messages = getattr(run_output, "messages", None) or []
    return max(1, sum(1 for m in messages if getattr(m, "role", None) == "assistant"))


def extract_json_objects(raw: str) -> list[dict[str, Any]]:
    """Decode all top-level JSON objects embedded in `raw` using JSONDecoder.raw_decode."""
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    idx = 0
    while (pos := raw.find("{", idx)) != -1:
        try:
            obj, end = decoder.raw_decode(raw, pos)
        except json.JSONDecodeError:
            idx = pos + 1
            continue
        if isinstance(obj, dict):
            found.append(obj)
        idx = end
    return found


def extract_json_object(raw: str) -> str:
    """Return the last valid JSON object in `raw` (models place final answers after examples)."""
    objects = extract_json_objects(raw)
    return json.dumps(objects[-1]) if objects else raw.strip()


def _parse_structured[M: BaseModel](content: Any, schema: type[M]) -> M:
    if isinstance(content, schema):
        return content
    if isinstance(content, dict):
        return schema.model_validate(content)
    raw = str(content or "")
    candidates = extract_json_objects(raw)
    if not candidates:
        return schema.model_validate(json.loads(raw))
    last_err: Exception | None = None
    for obj in reversed(candidates):
        try:
            return schema.model_validate(obj)
        except ValueError as exc:
            last_err = exc
    raise last_err if last_err is not None else ValueError("No valid JSON candidate matched schema")


class AgnoRunner:
    """Runs Agno agents against OpenRouter with failover, circuit breaker, and budget guard."""

    def __init__(
        self,
        settings: Settings,
        *,
        persist_budget: bool = True,
        state_dir: Path | None = None,
    ) -> None:
        self._settings = settings
        self._bucket = TokenBucket(settings.rpm_limit)
        self._state_dir = (
            (state_dir if state_dir is not None else settings.log_path.parent)
            if persist_budget
            else None
        )
        self._budget = DailyBudget(settings.daily_budget, state_dir=self._state_dir)
        self._cooldown_lock = threading.Lock()
        self._cooldown_until: dict[str, float] = self._load_cooldowns()
        self._no_native_schema: set[str] = set()

    def _cooldown_file(self) -> Path | None:
        return self._state_dir / "model_cooldown.json" if self._state_dir else None

    def _read_disk_cooldowns(self, path: Path) -> dict[str, float]:
        if not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            now = time.time()
            return {str(k): float(v) for k, v in raw.items() if float(v) > now}
        except (OSError, ValueError, AttributeError):
            return {}

    def _load_cooldowns(self) -> dict[str, float]:
        path = self._cooldown_file()
        if path is None:
            return {}
        with _state_lock(path):
            return self._read_disk_cooldowns(path)

    def _set_cooldown(self, model_id: str, until: float) -> None:
        with self._cooldown_lock:
            self._cooldown_until[model_id] = until
            self._save_cooldowns_locked(cleared=())

    def _clear_cooldown(self, model_id: str) -> None:
        with self._cooldown_lock:
            if model_id not in self._cooldown_until:
                return
            self._cooldown_until.pop(model_id, None)
            self._save_cooldowns_locked(cleared=(model_id,))

    def _save_cooldowns_locked(self, *, cleared: tuple[str, ...]) -> None:
        if (path := self._cooldown_file()) is None:
            return
        with _state_lock(path):
            disk = self._read_disk_cooldowns(path)
            now = time.time()
            merged = {k: v for k, v in disk.items() if k not in cleared and v > now}
            for k, v in self._cooldown_until.items():
                if v > now:
                    merged[k] = max(merged.get(k, 0.0), v)
            self._cooldown_until = merged
            _atomic_write_json(path, merged)

    def _save_cooldowns(self) -> None:
        with self._cooldown_lock:
            self._save_cooldowns_locked(cleared=())

    def run_text(
        self,
        *,
        name: str,
        instructions: tuple[str, ...],
        prompt: str,
        tools: list[ToolFn] | None = None,
        temperature: float = 0.0,
    ) -> tuple[str, str]:
        content, model_id = self._invoke(name, instructions, prompt, tools, temperature, None)
        return str(content or "").strip(), model_id

    def run_structured(
        self,
        *,
        name: str,
        instructions: tuple[str, ...],
        prompt: str,
        schema: type[TModel],
        tools: list[ToolFn] | None = None,
        temperature: float = 0.0,
    ) -> tuple[TModel, str]:
        parsed, model_id = self._invoke(name, instructions, prompt, tools, temperature, schema)
        if not isinstance(parsed, schema):
            raise ValueError(f"Expected {schema.__name__}, got {type(parsed).__name__}")
        return parsed, model_id

    def _models(self) -> list[str]:
        primary, fallback = self._settings.primary_model, self._settings.fallback_model
        models = [primary, fallback] if fallback and fallback != primary else [primary]
        disk = self._load_cooldowns()
        now = time.time()
        with self._cooldown_lock:
            for k, v in disk.items():
                if v > now:
                    self._cooldown_until[k] = max(self._cooldown_until.get(k, 0.0), v)
            return sorted(models, key=lambda m: self._cooldown_until.get(m, 0.0) > now)

    def _model(self, model_id: str, temperature: float) -> OpenRouter:
        api_key = self._settings.openrouter_api_key.get_secret_value()
        if not api_key:
            raise ConfigError("OPENROUTER_API_KEY is not set. Add it to .env or your environment.")
        return OpenRouter(
            id=model_id,
            api_key=api_key,
            temperature=temperature,
            timeout=self._settings.model_timeout_s,
            max_retries=0,
            default_headers={"X-Title": "Lodestar"},
        )

    def _invoke_model_mode(
        self,
        model: OpenRouter,
        model_id: str,
        name: str,
        instructions: tuple[str, ...],
        prompt: str,
        tools: list[ToolFn] | None,
        schema: type[BaseModel] | None,
        *,
        use_native_schema: bool,
    ) -> Any:
        native = schema if (schema is not None and use_native_schema) else None
        prompt_hints = list(instructions)
        if schema is not None and native is None:
            prompt_hints.append(
                "Respond ONLY with valid JSON matching this schema: "
                + json.dumps(schema.model_json_schema())
            )
        for attempt in range(self._settings.max_retries + 1):
            self._budget.check(1)
            self._bucket.acquire()
            try:
                content = self._call(model, name, prompt_hints, prompt, tools, native)
                if schema is not None:
                    return _parse_structured(content, schema)
                text = str(content or "").strip()
                if not text:
                    raise RuntimeError("Model returned empty response.")
                return text
            except (BudgetExceededError, ConfigError):
                raise
            except Exception as exc:
                # On native output_schema, Agno wraps unsupported response_format as generic
                # "Provider returned error": skip retries/cooldown so _invoke can try prompt JSON.
                if use_native_schema and _is_ambiguous_provider_error(exc):
                    raise
                if attempt < self._settings.max_retries and _is_retryable(exc):
                    time.sleep(_backoff_s(attempt))
                    continue
                if _is_retryable(exc):
                    self._set_cooldown(model_id, time.time() + _COOLDOWN_S)
                raise

    def _invoke(
        self,
        name: str,
        instructions: tuple[str, ...],
        prompt: str,
        tools: list[ToolFn] | None,
        temperature: float,
        schema: type[BaseModel] | None,
    ) -> tuple[Any, str]:
        """Try each model in turn; fall back to prompt JSON and cache native-schema capability."""
        last_error: Exception | None = None
        for model_id in self._models():
            model = self._model(model_id, temperature)
            if schema is None:
                modes: tuple[bool, ...] = (False,)
            else:
                with self._cooldown_lock:
                    try_native = model_id not in self._no_native_schema
                modes = (True, False) if try_native else (False,)
            native_failed = False
            for use_native in modes:
                try:
                    result = self._invoke_model_mode(
                        model,
                        model_id,
                        name,
                        instructions,
                        prompt,
                        tools,
                        schema,
                        use_native_schema=use_native,
                    )
                    if native_failed and not use_native:
                        with self._cooldown_lock:
                            self._no_native_schema.add(model_id)
                    self._clear_cooldown(model_id)
                    return result, model_id
                except (BudgetExceededError, ConfigError):
                    raise
                except Exception as exc:
                    last_error = exc
                    if use_native and _is_ambiguous_provider_error(exc):
                        native_failed = True
                        continue  # try prompt JSON on the same model before blaming rate limit
                    if _is_retryable(exc):
                        break  # clear upstream 429/5xx -> move immediately to next model
                    if use_native and not isinstance(exc, _NON_RETRYABLE_TYPES):
                        native_failed = True
        raise ModelUnavailableError(f"All models failed for '{name}': {last_error}") from last_error

    def _call(
        self,
        model: OpenRouter,
        name: str,
        instructions: list[str],
        prompt: str,
        tools: list[ToolFn] | None,
        output_schema: type[BaseModel] | None,
    ) -> Any:
        agent = Agent(
            name=name,
            model=model,
            instructions=instructions,
            tools=tools or [],
            tool_call_limit=self._settings.max_tool_iterations,
            output_schema=output_schema,
            markdown=False,
        )
        with _quiet_agno_logger():
            try:
                output = agent.run(prompt)
            except Exception:
                if (ledger := current_ledger()) is not None:
                    ledger.record_model_request(1)
                raise
        if (err := _run_error_detail(output)) is not None:
            if (ledger := current_ledger()) is not None:
                ledger.record_model_request(1)
            raise RuntimeError(err)
        turns = _assistant_turns(output)
        self._budget.record_extra(turns)
        if (ledger := current_ledger()) is not None:
            ledger.record_model_request(turns)
        return output.content
