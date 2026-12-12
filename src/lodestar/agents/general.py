"""General specialist: reasoning, calculator, and mock web search. No document access."""

from __future__ import annotations

from collections.abc import Callable

from lodestar.agents.models import AgentRunner
from lodestar.agents.prompts import GENERAL_HYBRID_INSTRUCTIONS, GENERAL_INSTRUCTIONS
from lodestar.schemas import Handoff


class GeneralAgent:
    """Owns `calculator` and `web_search`; has no access to document tools."""

    def __init__(self, runner: AgentRunner, tools: list[Callable[..., str]]) -> None:
        self._runner = runner
        self._tools = tools

    def answer(self, query: str) -> tuple[str, str]:
        return self._runner.run_text(
            name="general",
            instructions=GENERAL_INSTRUCTIONS,
            prompt=query,
            tools=self._tools,
        )

    def answer_from_handoff(self, handoff: Handoff) -> tuple[str, str]:
        """Answer from the typed hand-off only, never from the Retriever's free text."""
        return self._runner.run_text(
            name="general_hybrid",
            instructions=GENERAL_HYBRID_INSTRUCTIONS,
            prompt=handoff.model_dump_json(indent=2),
            tools=self._tools,
        )
