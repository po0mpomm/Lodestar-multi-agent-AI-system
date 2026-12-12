"""Deterministic stand-in for the LLM runtime, used by offline tests and the stub evaluation."""

from __future__ import annotations

import json
from typing import Any

from lodestar.agents.models import AgentRunner, TModel, ToolFn
from lodestar.ledger import current_ledger

_STUB_MODEL = "stub-model"
_DOC_KEYWORDS = ("revenue", "retention", "pto", "sla", "margin")


def _tool(tools: list[ToolFn] | None, name: str) -> ToolFn:
    return next(t for t in tools or [] if t.__name__ == name)


def _count_request() -> None:
    if (ledger := current_ledger()) is not None:
        ledger.record_model_request(1)


class StubAgentRunner(AgentRunner):
    """Calls the real tools but replaces the model's language with fixed, checkable text."""

    def __init__(self) -> None:
        self.prompts_seen: list[tuple[str, str]] = []

    def run_text(
        self,
        *,
        name: str,
        instructions: tuple[str, ...],
        prompt: str,
        tools: list[ToolFn] | None = None,
        temperature: float = 0.0,
    ) -> tuple[str, str]:
        self.prompts_seen.append((name, prompt))
        _count_request()
        return self._text_for(name, prompt, tools), _STUB_MODEL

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
        self.prompts_seen.append((name, prompt))
        _count_request()
        return schema.model_validate(self._payload_for(name, prompt, tools)), _STUB_MODEL

    def _text_for(self, name: str, prompt: str, tools: list[ToolFn] | None) -> str:
        if name == "general":
            return self._general_text(prompt, tools)
        if name == "retriever":
            _tool(tools, "search_documents")(prompt, 5)
            ledger = current_ledger()
            chunks = ledger.ordered_chunks() if ledger is not None else []
            if not chunks:
                return "The indexed documents do not cover this question."
            top = chunks[0]
            excerpt = top.text[:220].replace("\n", " ")
            return f"Based on the document: {excerpt} [{top.chunk_id}, deadbeef1234:9]."
        if name == "general_hybrid":
            fact = json.loads(prompt)["facts"][0]
            value = self._calculate(tools, f"{fact['value']} * 1.12")
            return f"Projected revenue is {value} [{fact['chunk_id']}]."
        return "Stub response."

    def _general_text(self, prompt: str, tools: list[ToolFn] | None) -> str:
        if "18%" in prompt:
            expression = "18% of 2,450"
        elif prompt.lower().startswith("calculate"):
            expression = prompt[len("calculate") :].strip()
        elif "search the web" in prompt.lower() or "web search" in prompt.lower():
            raw = _tool(tools, "web_search")(prompt)
            data = json.loads(raw)
            titles = ", ".join(r["title"] for r in data.get("results", [])) or "none"
            return f"Mock web search results: {titles} (mocked fixture)."
        else:
            return "Hello! I am Lodestar."
        return f"Result is {self._calculate(tools, expression)}."

    def _payload_for(self, name: str, prompt: str, tools: list[ToolFn] | None) -> dict[str, Any]:
        if name == "classifier":
            is_doc = any(word in prompt.lower() for word in _DOC_KEYWORDS)
            return {
                "route": "document" if is_doc else "general",
                "confidence": 0.9,
                "reason": "stub classification",
            }
        if name == "retriever_handoff":
            _tool(tools, "search_documents")(prompt, 5)
            ledger = current_ledger()
            chunks = ledger.ordered_chunks() if ledger is not None else []
            if not chunks:
                return {"question": prompt, "facts": []}
            top = chunks[0]
            return {
                "question": prompt,
                "facts": [
                    {
                        "chunk_id": top.chunk_id,
                        "source": top.source,
                        "statement": "FY2025 annual revenue",
                        "value": 48.0,
                        "unit": "M USD",
                    }
                ],
            }
        raise AssertionError(f"Unexpected structured call: {name}")

    @staticmethod
    def _calculate(tools: list[ToolFn] | None, expression: str) -> float:
        return float(json.loads(_tool(tools, "calculator")(expression))["value"])
