"""Mocked web search behind a replaceable Protocol interface."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from lodestar.errors import ToolInputError

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_FIXTURE = Path("data/mock_web.json")


class WebSearchHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    title: str
    url: str
    snippet: str
    mock: bool = True


class WebSearchOutput(BaseModel):
    model_config = ConfigDict(frozen=True)

    query: str
    results: list[WebSearchHit] = Field(default_factory=list)
    note: str = "Mock web search results (offline fixture)."


class WebSearchProvider(Protocol):
    def search(self, query: str, *, limit: int = 3) -> WebSearchOutput: ...


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1}


def _resolve_fixture(path: Path) -> Path:
    if path.exists():
        return path
    if not path.is_absolute():
        fallback = _REPO_ROOT / path
        if fallback.exists():
            return fallback
    return path


class MockWebSearch:
    """Offline keyword-scored web search backed by a cached local JSON fixture."""

    def __init__(self, fixture_path: Path = _DEFAULT_FIXTURE) -> None:
        self._fixture_path = fixture_path
        self._entries: list[dict[str, Any]] | None = None
        self._lock = threading.Lock()

    def _load_entries(self) -> list[dict[str, Any]] | None:
        if self._entries is not None:
            return self._entries
        with self._lock:
            if self._entries is not None:
                return self._entries
            resolved = _resolve_fixture(self._fixture_path)
            if not resolved.exists():
                return None
            try:
                loaded = json.loads(resolved.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ToolInputError(
                    f"Mock web search fixture '{resolved.name}' is invalid: {exc}"
                ) from exc
            if not isinstance(loaded, list):
                raise ToolInputError(
                    f"Mock web search fixture '{resolved.name}' must be a JSON list."
                )
            self._entries = loaded
            return self._entries

    def search(self, query: str, *, limit: int = 3) -> WebSearchOutput:
        entries = self._load_entries()
        if entries is None:
            return WebSearchOutput(query=query, results=[], note="Mock fixture not found.")

        q_tokens = _tokens(query)
        scored: list[tuple[int, WebSearchHit]] = []
        for entry in entries:
            if not isinstance(entry, dict) or not {"title", "url", "snippet"}.issubset(entry):
                raise ToolInputError("Mock web search fixture entry is missing required fields.")
            haystack = f"{entry['title']} {entry['snippet']}"
            overlap = len(q_tokens & _tokens(haystack))
            if overlap > 0:
                scored.append(
                    (
                        overlap,
                        WebSearchHit(
                            title=str(entry["title"]),
                            url=str(entry["url"]),
                            snippet=str(entry["snippet"]),
                            mock=True,
                        ),
                    )
                )
        scored.sort(key=lambda item: item[0], reverse=True)
        hits = [hit for _, hit in scored[:limit]]
        note = (
            "Mock web search results (offline fixture)."
            if hits
            else "No mock web search results matched the query."
        )
        return WebSearchOutput(query=query, results=hits, note=note)
