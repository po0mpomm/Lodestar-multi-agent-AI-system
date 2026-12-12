"""Per-request evidence ledger backed by ContextVar for framework-independent tracing."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from lodestar.schemas import RetrievedChunk, ToolCall


@dataclass(slots=True)
class RequestLedger:
    """Mutable per-request accumulator; never shared across concurrent requests."""

    tool_calls: list[ToolCall] = field(default_factory=list)
    retrieved_chunks: dict[str, RetrievedChunk] = field(default_factory=dict)
    model_requests: int = 0
    fatal_error: Exception | None = None

    def record_tool_call(self, call: ToolCall) -> None:
        self.tool_calls.append(call)

    def record_chunks(self, chunks: list[RetrievedChunk]) -> None:
        for chunk in chunks:
            self.retrieved_chunks.setdefault(chunk.chunk_id, chunk)

    def record_model_request(self, count: int = 1) -> None:
        self.model_requests += count

    def record_fatal_error(self, exc: Exception) -> None:
        if self.fatal_error is None:
            self.fatal_error = exc

    def ordered_chunks(self) -> list[RetrievedChunk]:
        return list(self.retrieved_chunks.values())


_ACTIVE_LEDGER: ContextVar[RequestLedger | None] = ContextVar("lodestar_ledger", default=None)


def current_ledger() -> RequestLedger | None:
    """Return the active request ledger if inside a `use_ledger` scope."""
    return _ACTIVE_LEDGER.get()


@contextmanager
def use_ledger() -> Iterator[RequestLedger]:
    """Bind a fresh RequestLedger for the duration of a single query."""
    ledger = RequestLedger()
    token = _ACTIVE_LEDGER.set(ledger)
    try:
        yield ledger
    finally:
        _ACTIVE_LEDGER.reset(token)
