"""Retriever specialist: document tools only, plus the typed hand-off to the General agent."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

from lodestar.agents.models import AgentRunner
from lodestar.agents.prompts import (
    RETRIEVER_HANDOFF_EXTRACT_INSTRUCTIONS,
    RETRIEVER_HANDOFF_INSTRUCTIONS,
    RETRIEVER_INSTRUCTIONS,
)
from lodestar.errors import ModelUnavailableError
from lodestar.ledger import current_ledger
from lodestar.retrieval.context import AssembledPassage, format_context_blocks
from lodestar.schemas import Fact, Handoff

logger = logging.getLogger(__name__)

# Strip page/section markers, standard IDs (ISO-27001), fiscal years, and quarter tags.
_NON_METRIC_RE = re.compile(
    r"\b(?:page\s+\d+|section\s+\d+(?:\.\d+)*|[a-z]{2,}-\d+|"
    r"fy\s*20\d{2}|q[1-4](?:[- ]20\d{2})?|20\d{2}|19\d{2})\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<![a-zA-Z0-9-])(?:-?\d[\d,]*(?:\.\d+)?)")
_DOC_TOOLS = frozenset({"search_documents", "lookup_document"})
_FALLBACK_FACTS = 3
_STATEMENT_CHARS = 280


def _first_metric_number(text: str) -> float | None:
    """Return the first numeric metric in `text`, ignoring page/section markers and years."""
    cleaned = _NON_METRIC_RE.sub(" ", text)
    match = _NUMBER_RE.search(cleaned)
    return float(match.group().replace(",", "")) if match else None


def _verified_handoff(handoff: Handoff) -> Handoff:
    """Keep only facts whose chunk_id was genuinely retrieved into the active RequestLedger."""
    ledger = current_ledger()
    if ledger is None:
        return handoff
    valid_ids = {c.chunk_id for c in ledger.ordered_chunks()}
    if not valid_ids:
        return Handoff(question=handoff.question, facts=[])
    kept = [f for f in handoff.facts if f.chunk_id in valid_ids]
    return Handoff(question=handoff.question, facts=kept)


def _doc_tool_ran() -> bool:
    ledger = current_ledger()
    return ledger is not None and any(tc.name in _DOC_TOOLS and tc.ok for tc in ledger.tool_calls)


class RetrieverAgent:
    """Owns `search_documents` and `lookup_document`; has no access to other tools."""

    def __init__(self, runner: AgentRunner, tools: list[Callable[..., str]]) -> None:
        self._runner = runner
        self._tools = tools

    def answer(self, query: str) -> tuple[str, str]:
        return self._runner.run_text(
            name="retriever",
            instructions=RETRIEVER_INSTRUCTIONS,
            prompt=query,
            tools=self._tools,
        )

    def extract_handoff(self, query: str) -> tuple[Handoff, str]:
        """Return verified facts a downstream calculation needs, as a typed `Handoff`.

        Tries one-shot tool+schema extraction first. A clean empty-facts refusal after retrieval
        is honoured immediately (never overridden by regex scraping). Only if extraction fails
        or skips retrieval do we ensure chunks exist and run a tool-free structured pass before
        resorting to deterministic fallback.
        """
        try:
            handoff, model = self._runner.run_structured(
                name="retriever_handoff",
                instructions=RETRIEVER_HANDOFF_INSTRUCTIONS,
                prompt=query,
                schema=Handoff,
                tools=self._tools,
            )
        except (ModelUnavailableError, ValueError) as exc:
            logger.warning("One-shot structured hand-off failed (%s); trying two-step.", exc)
        else:
            if _doc_tool_ran():
                if not handoff.facts:
                    return Handoff(question=query, facts=[]), model
                verified = _verified_handoff(handoff)
                if verified.facts:
                    return verified, model
                logger.warning("One-shot hand-off cited unretrieved chunk IDs; trying two-step.")
            else:
                logger.warning("One-shot hand-off skipped document tools; forcing retrieval.")

        self._ensure_chunks_retrieved(query)
        two_step = self._extract_from_ledger_with_llm(query)
        if two_step is not None:
            return two_step
        return self._handoff_from_chunks(query), "deterministic-fallback"

    def _ensure_chunks_retrieved(self, query: str) -> None:
        ledger = current_ledger()
        if ledger is None or ledger.ordered_chunks():
            return
        search = next((t for t in self._tools if t.__name__ == "search_documents"), None)
        if search is not None:
            search(query)

    def _extract_from_ledger_with_llm(self, query: str) -> tuple[Handoff, str] | None:
        ledger = current_ledger()
        chunks = ledger.ordered_chunks() if ledger is not None else []
        if not chunks:
            return Handoff(question=query, facts=[]), "no-evidence"
        passages = [
            AssembledPassage(
                doc_id=c.doc_id,
                source=c.source,
                locator=c.locator,
                chunk_ids=(c.chunk_id,),
                text=c.text,
                best_rank=idx,
            )
            for idx, c in enumerate(chunks[:_FALLBACK_FACTS])
        ]
        prompt = f"Question: {query}\n\n{format_context_blocks(passages)}"
        try:
            handoff, model = self._runner.run_structured(
                name="retriever_handoff_extract",
                instructions=RETRIEVER_HANDOFF_EXTRACT_INSTRUCTIONS,
                prompt=prompt,
                schema=Handoff,
                tools=None,
            )
        except (ModelUnavailableError, ValueError) as exc:
            logger.warning("Tool-free structured hand-off failed (%s); using fallback.", exc)
            return None
        if not handoff.facts:
            # Clean LLM refusal: chunks do not contain the requested metric.
            return Handoff(question=query, facts=[]), model
        verified = _verified_handoff(handoff)
        return (verified, model) if verified.facts else None

    def _handoff_from_chunks(self, query: str) -> Handoff:
        ledger = current_ledger()
        if ledger is None:
            return Handoff(question=query, facts=[])
        facts = [
            Fact(
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                statement=chunk.text[:_STATEMENT_CHARS],
                value=_first_metric_number(chunk.text),
            )
            for chunk in ledger.ordered_chunks()[:_FALLBACK_FACTS]
        ]
        return Handoff(question=query, facts=facts)
