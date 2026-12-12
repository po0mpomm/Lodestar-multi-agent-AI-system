"""Shared data contracts: frozen dataclasses internally, Pydantic at boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Route(StrEnum):
    MATH = "math"
    DOCUMENT = "document"
    GENERAL = "general"
    HYBRID = "hybrid"


@dataclass(frozen=True, slots=True)
class Section:
    """Logical document unit emitted by loaders before chunking."""

    locator: str
    text: str


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    """Chunk ready for deduplication and embedding."""

    doc_id: str
    ordinal: int
    locator: str
    text: str
    text_sha256: str


@dataclass(frozen=True, slots=True)
class IngestReport:
    """Summary returned by the offline ingestion pipeline."""

    added: int
    updated: int
    skipped: int
    removed: int
    chunks_embedded: int
    chunks_reused: int
    elapsed_s: float


class RouteDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    route: Route
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    source: Literal["rule", "llm", "fallback"] = "rule"


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    source: str
    locator: str
    text: str
    cosine_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None


class ToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    arguments: dict[str, Any]
    latency_ms: int
    ok: bool = True
    error: str | None = None


class Fact(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    source: str
    statement: str
    value: float | None = None
    unit: str | None = None


class Handoff(BaseModel):
    model_config = ConfigDict(frozen=True)

    question: str
    facts: list[Fact]


class AssistantResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    answer: str
    route: Route
    route_reason: str
    route_source: Literal["rule", "llm", "fallback"]
    agents: list[str]
    chunks: list[RetrievedChunk]
    tool_calls: list[ToolCall]
    model: str
    model_requests: int
    grounded: bool
    latency_ms: int
