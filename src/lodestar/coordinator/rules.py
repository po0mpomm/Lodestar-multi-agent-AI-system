"""Deterministic, linear-time query router. Abstains (returns None) whenever intent is unclear."""

from __future__ import annotations

import re
from collections.abc import Iterable

from lodestar.schemas import Route, RouteDecision

_GREETING_RE = re.compile(
    r"^\s*(?:(?:hi|hello|hey)(?:[!., ]+(?:there|who are you|how are you|what can you do))?|"
    r"thanks|thank you|good (?:morning|afternoon|evening)|who are you|what can you do)[!?. ]*$",
    re.IGNORECASE,
)
_PURE_ARITHMETIC_RE = re.compile(
    r"^\s*(?:(?:what(?:'s|\s+is)|how\s+much\s+is|calculate|compute|evaluate)\s+)?"
    r"[-+*/^().%$\d,\s]+(?:\s*(?:percent\s+)?of\s+\$?[\d,.\s]+)?[? ]*$",
    re.IGNORECASE,
)
_ARITH_OP_RE = re.compile(r"\d\s*[+*/^]\s*\d|\d\s+-\s+\d")
_MATH_OPERATOR_RE = re.compile(r"[+*/^%]|\d\s+-\s+\d|\bof\b|\bpercent\b", re.IGNORECASE)
_PCT_OF_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|\s+percent)\s+(?:of|on)\s+\$?\d",
    re.IGNORECASE,
)
_PCT_OF_QUERY_RE = re.compile(
    r"^\s*(?:(?:what(?:'s|\s+is)|calculate|compute|find|how\s+much\s+is)\s+)?"
    r"\d+(?:\.\d+)?\s*(?:%|\s+percent)\s+(?:of|on)\s+\$?[\d,.]+",
    re.IGNORECASE,
)
_PCT_CHANGE_QUERY_RE = re.compile(
    r"^\s*(?:(?:what(?:'s|\s+is)|calculate|compute|find|how\s+much\s+is)\s+)?"
    r"\d+(?:\.\d+)?\s*(?:%|\s+percent)\s+"
    r"(?:growth|increase|decrease|reduction|decline|discount)\s+"
    r"(?:on|off|over|from)\s+\$?[\d,.]+[? ]*$",
    re.IGNORECASE,
)
_PCT_CHANGE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|\s+percent)\s+(?:growth|increase|decrease|reduction|discount)\b",
    re.IGNORECASE,
)
_STRICT_CALC_VERB_RE = re.compile(
    r"\b(?:calculate|compute|multiply|divide|subtract)\b",
    re.IGNORECASE,
)
_CONTEXTUAL_CALC_RE = re.compile(
    r"\b(?:(?:project|add)\s+(?:a\s+)?\$?\d+"
    r"|(?:double|triple|halve)\s+(?:the\s+)?(?:revenue|margin|budget|cost|stipend|salary|price|value|figure|amount|rate))\b",
    re.IGNORECASE,
)

_DOC_MODIFIER = (
    r"(?:(?:annual|performance|remote\s+work|security|engineering|product|customer|onboarding)\s+)"
)
_SPECIFIC_DOC_NOUN = r"(?:report|documents?|faq|pdf|handbook|runbook)"
_ANY_DOC_NOUN = r"(?:report|documents?|policy|faq|pdf|handbook|runbook|guide|file|note)"
_DOC_PHRASE_RE = re.compile(
    rf"\b(?:(?:our|this|my|your|company|internal|indexed)\s+{_DOC_MODIFIER}{{0,2}}{_ANY_DOC_NOUN}"
    rf"|the\s+{_DOC_MODIFIER}{{1,2}}{_ANY_DOC_NOUN}"
    rf"|the\s+{_SPECIFIC_DOC_NOUN}"
    rf"|according to\s+(?:the|our|this)\s+{_DOC_MODIFIER}{{0,2}}{_ANY_DOC_NOUN}"
    rf"|in\s+(?:the|our|this)\s+{_DOC_MODIFIER}{{0,2}}{_SPECIFIC_DOC_NOUN}"
    r"|knowledge base)\b",
    re.IGNORECASE,
)
_WEB_PHRASE_RE = re.compile(
    r"\b(?:search the web|web search|search online|look up online|latest news)\b",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_MIN_TITLE_TOKEN_LEN = 4
_MIN_TITLE_OVERLAP = 2
_GENERIC_TITLE_TOKENS = frozenset(
    {"annual", "report", "policy", "note", "notes", "document", "product", "guide", "handbook"}
)


def _decide(route: Route, confidence: float, reason: str) -> RouteDecision:
    return RouteDecision(route=route, confidence=confidence, reason=reason, source="rule")


class RuleRouter:
    """Regex and per-title token-set router; costs no model calls."""

    def __init__(self, doc_titles: Iterable[str] = ()) -> None:
        title_sets: list[frozenset[str]] = []
        all_tokens: set[str] = set()
        for title in doc_titles:
            tokens = frozenset(
                tok
                for tok in _TOKEN_RE.findall(title.lower())
                if len(tok) >= _MIN_TITLE_TOKEN_LEN
                and not tok.isdigit()
                and tok not in _GENERIC_TITLE_TOKENS
            )
            all_tokens.update(tokens)
            if len(tokens) >= _MIN_TITLE_OVERLAP:
                title_sets.append(tokens)
        self._title_sets: tuple[frozenset[str], ...] = tuple(title_sets)
        self._all_title_tokens: frozenset[str] = frozenset(all_tokens)

    def has_doc_signal(self, query: str) -> bool:
        if _DOC_PHRASE_RE.search(query):
            return True
        if not self._title_sets:
            return False
        q_tokens = set(_TOKEN_RE.findall(query.lower()))
        return any(len(q_tokens & tset) >= _MIN_TITLE_OVERLAP for tset in self._title_sets)

    def has_soft_doc_hint(self, query: str) -> bool:
        """Softer lexical hint (single title token or doc noun) used ONLY on classifier fallback."""
        if self.has_doc_signal(query):
            return True
        q_tokens = set(_TOKEN_RE.findall(query.lower()))
        return bool(q_tokens & self._all_title_tokens)

    def classify(self, query: str) -> RouteDecision | None:
        text = query.strip()
        return self._conversational(text) or self._by_signals(text)

    @staticmethod
    def _conversational(text: str) -> RouteDecision | None:
        if not text:
            return _decide(Route.GENERAL, 1.0, "empty query")
        if _GREETING_RE.match(text):
            return _decide(Route.GENERAL, 0.99, "greeting/conversational")
        return None

    def _by_signals(self, text: str) -> RouteDecision | None:
        has_doc = self.has_doc_signal(text)
        has_calc = bool(
            _STRICT_CALC_VERB_RE.search(text)
            or _CONTEXTUAL_CALC_RE.search(text)
            or _PCT_OF_RE.search(text)
            or _PCT_CHANGE_RE.search(text)
            or _ARITH_OP_RE.search(text)
        )
        if has_doc and has_calc:
            return _decide(Route.HYBRID, 0.92, "document reference + calculation signal")
        if has_doc:
            return _decide(Route.DOCUMENT, 0.92, "explicit document or title reference")
        if (
            (_PURE_ARITHMETIC_RE.match(text) and _MATH_OPERATOR_RE.search(text))
            or _PCT_OF_QUERY_RE.match(text)
            or _PCT_CHANGE_QUERY_RE.match(text)
        ):
            return _decide(Route.MATH, 0.98, "pure arithmetic or percentage expression")
        if _WEB_PHRASE_RE.search(text):
            return _decide(Route.GENERAL, 0.95, "explicit web/external query")
        return None
