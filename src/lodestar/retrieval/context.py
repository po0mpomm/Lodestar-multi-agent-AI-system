"""Context assembly: merge adjacent chunks, pack to a token budget, validate citations."""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from dataclasses import dataclass

from lodestar.schemas import RetrievedChunk

TokenCounter = Callable[[str], int]

_CHUNK_ID = r"[a-f0-9]{12}:\d+"
_CHUNK_ID_RE = re.compile(_CHUNK_ID)
_CITATION_RE = re.compile(rf"\[({_CHUNK_ID}(?:\s*,\s*{_CHUNK_ID})*)\]")
_EVIDENCE_TAG_RE = re.compile(r"</?document_evidence\b[^>]*>", re.IGNORECASE)
_NO_EVIDENCE = "NO_EVIDENCE_FOUND"


@dataclass(frozen=True, slots=True)
class AssembledPassage:
    doc_id: str
    source: str
    locator: str
    chunk_ids: tuple[str, ...]
    text: str
    best_rank: int


_LOCATOR_RANGE_MIN = 3


def _format_locators(locators: list[str]) -> str:
    unique: list[str] = []
    for loc in locators:
        if not unique or unique[-1] != loc:
            unique.append(loc)
    if len(unique) == 1:
        return unique[0]
    if len(unique) >= _LOCATOR_RANGE_MIN:
        return f"{unique[0]} .. {unique[-1]}"
    return ", ".join(unique)


@dataclass(slots=True)
class _Run:
    """A maximal run of consecutive chunk ordinals from one document, with cached token cost."""

    doc_id: str
    source: str
    locators: list[str]
    chunk_ids: list[str]
    text: str
    best_rank: int
    first_ordinal: int
    last_ordinal: int
    tokens: int

    @classmethod
    def start(cls, rank: int, chunk: RetrievedChunk, tokens: int) -> _Run:
        ordinal = _ordinal(chunk)
        return cls(
            doc_id=chunk.doc_id,
            source=chunk.source,
            locators=[chunk.locator],
            chunk_ids=[chunk.chunk_id],
            text=chunk.text,
            best_rank=rank,
            first_ordinal=ordinal,
            last_ordinal=ordinal,
            tokens=tokens,
        )

    def freeze(self) -> AssembledPassage:
        return AssembledPassage(
            doc_id=self.doc_id,
            source=self.source,
            locator=_format_locators(self.locators),
            chunk_ids=tuple(self.chunk_ids),
            text=self.text,
            best_rank=self.best_rank,
        )


def _ordinal(chunk: RetrievedChunk) -> int:
    tail = chunk.chunk_id.rpartition(":")[2]
    return int(tail) if tail.isdigit() else 0


def merge_overlapping(head: str, tail: str) -> str:
    """Join two adjacent chunks, dropping the words they share.

    The longest suffix of `head` that is also a prefix of `tail` is found with the KMP
    failure function over `tail + sentinel + head`, so the cost is linear in word count.
    """
    head_words, tail_words = head.split(), tail.split()
    if not head_words or not tail_words:
        return head or tail

    window = min(len(head_words), len(tail_words))
    seq = [*tail_words[:window], "\x00", *head_words[-window:]]
    failure = [0] * len(seq)
    matched = 0
    for i in range(1, len(seq)):
        while matched and seq[matched] != seq[i]:
            matched = failure[matched - 1]
        matched += seq[matched] == seq[i]
        failure[i] = matched

    overlap = failure[-1]
    if not overlap:
        return f"{head}\n{tail}"
    rest = " ".join(tail_words[overlap:])
    return f"{head} {rest}" if rest else head


def _combine_runs(left: _Run, right: _Run, count_tokens: TokenCounter) -> _Run:
    merged_text = merge_overlapping(left.text, right.text)
    return _Run(
        doc_id=left.doc_id,
        source=left.source,
        locators=[*left.locators, *right.locators],
        chunk_ids=[*left.chunk_ids, *right.chunk_ids],
        text=merged_text,
        best_rank=min(left.best_rank, right.best_rank),
        first_ordinal=left.first_ordinal,
        last_ordinal=right.last_ordinal,
        tokens=count_tokens(merged_text),
    )


def assemble_context(
    chunks: list[RetrievedChunk], *, budget_tokens: int, count_tokens: TokenCounter
) -> list[AssembledPassage]:
    """Select top-ranked chunks fitting `budget_tokens`, merging adjacent runs incrementally."""
    runs: list[_Run] = []
    seen_ids: set[str] = set()
    total_tokens = 0

    for rank, chunk in enumerate(chunks):
        if chunk.chunk_id in seen_ids:
            continue
        seen_ids.add(chunk.chunk_id)
        ordinal = _ordinal(chunk)
        left_idx = next(
            (
                i
                for i, r in enumerate(runs)
                if r.doc_id == chunk.doc_id and r.last_ordinal + 1 == ordinal
            ),
            None,
        )
        right_idx = next(
            (
                i
                for i, r in enumerate(runs)
                if r.doc_id == chunk.doc_id and r.first_ordinal - 1 == ordinal
            ),
            None,
        )
        single = _Run.start(rank, chunk, count_tokens(chunk.text))

        if left_idx is None and right_idx is None:
            if total_tokens + single.tokens <= budget_tokens:
                runs.append(single)
                total_tokens += single.tokens
            continue

        if left_idx is not None and right_idx is not None:
            merged = _combine_runs(
                _combine_runs(runs[left_idx], single, count_tokens), runs[right_idx], count_tokens
            )
            old_tokens = runs[left_idx].tokens + runs[right_idx].tokens
            if total_tokens - old_tokens + merged.tokens <= budget_tokens:
                hi, lo = max(left_idx, right_idx), min(left_idx, right_idx)
                del runs[hi]
                runs[lo] = merged
                total_tokens += merged.tokens - old_tokens
            continue

        if left_idx is not None:
            merged = _combine_runs(runs[left_idx], single, count_tokens)
            old_tokens = runs[left_idx].tokens
            if total_tokens - old_tokens + merged.tokens <= budget_tokens:
                runs[left_idx] = merged
                total_tokens += merged.tokens - old_tokens
        elif right_idx is not None:
            merged = _combine_runs(single, runs[right_idx], count_tokens)
            old_tokens = runs[right_idx].tokens
            if total_tokens - old_tokens + merged.tokens <= budget_tokens:
                runs[right_idx] = merged
                total_tokens += merged.tokens - old_tokens

    return [run.freeze() for run in sorted(runs, key=lambda r: r.best_rank)]


def _attr(value: str) -> str:
    return html.escape(value.replace("\r", " ").replace("\n", " "), quote=True)


def _neutralise_tags(text: str) -> str:
    """Stop untrusted document text from closing or opening our evidence delimiters."""
    return _EVIDENCE_TAG_RE.sub(
        lambda m: m.group(0).replace("<", "&lt;").replace(">", "&gt;"), text
    )


def format_context_blocks(passages: list[AssembledPassage]) -> str:
    """Render passages as delimited data blocks; document text is never an instruction."""
    if not passages:
        return _NO_EVIDENCE
    return "\n\n".join(
        f'<document_evidence chunk_ids="{_attr(", ".join(p.chunk_ids))}" '
        f'source="{_attr(p.source)}" locator="{_attr(p.locator)}">\n'
        f"{_neutralise_tags(p.text)}\n"
        "</document_evidence>"
        for p in passages
    )


def strip_invalid_citations(answer: str, valid_ids: set[str]) -> tuple[str, bool]:
    """Drop citations that reference chunks we never retrieved.

    Returns the cleaned answer and whether at least one valid citation survived.
    """
    survived = False

    def keep_valid(match: re.Match[str]) -> str:
        nonlocal survived
        kept = [cid for cid in _CHUNK_ID_RE.findall(match.group(1)) if cid in valid_ids]
        survived = survived or bool(kept)
        return f"[{', '.join(kept)}]" if kept else ""

    cleaned = _CITATION_RE.sub(keep_valid, answer)
    cleaned = re.sub(r"(?<=\S)[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned).strip()
    return cleaned, survived
