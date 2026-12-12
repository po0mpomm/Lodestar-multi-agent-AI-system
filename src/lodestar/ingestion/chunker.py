"""Token-aware recursive text chunker with sentence-aligned overlap."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable

from lodestar.schemas import ChunkDraft, Section

TokenCounter = Callable[[str], int]

_SEPARATORS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\n\n+"),
    re.compile(r"\n+"),
    re.compile(r"(?<=[.!?])\s+"),
    re.compile(r"\s+"),
)


def _split_oversized(
    text: str, hard_cap: int, count_tokens: TokenCounter, sep_idx: int = 0
) -> list[str]:
    """Recursively split a single text block until every piece fits within hard_cap tokens."""
    text = text.strip()
    if not text:
        return []
    if count_tokens(text) <= hard_cap:
        return [text]

    if sep_idx >= len(_SEPARATORS):
        # Last resort: binary-search character slices so a giant unbroken token still fits.
        pieces: list[str] = []
        start = 0
        while start < len(text):
            lo, hi = start + 1, len(text)
            best = start + 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if count_tokens(text[start:mid]) <= hard_cap:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            pieces.append(text[start:best])
            start = best
        return pieces

    parts = [p.strip() for p in _SEPARATORS[sep_idx].split(text) if p.strip()]
    if len(parts) <= 1:
        return _split_oversized(text, hard_cap, count_tokens, sep_idx + 1)

    units: list[str] = []
    for part in parts:
        if count_tokens(part) <= hard_cap:
            units.append(part)
        else:
            units.extend(_split_oversized(part, hard_cap, count_tokens, sep_idx + 1))
    return units


def _tail_overlap_units(
    cur_units: list[str],
    cur_lens: list[int],
    *,
    overlap_tokens: int,
    max_overlap: int,
    count_tokens: TokenCounter,
) -> tuple[list[str], list[int], int]:
    """Select trailing units up to `overlap_tokens`, splitting the final paragraph if needed."""
    cap = min(overlap_tokens, max_overlap)
    if cap <= 0 or not cur_units:
        return [], [], 0

    ov_units: list[str] = []
    ov_lens: list[int] = []
    ov_sum = 0
    for prev_u, prev_l in zip(reversed(cur_units), reversed(cur_lens), strict=True):
        if ov_sum + prev_l <= cap:
            ov_units.append(prev_u)
            ov_lens.append(prev_l)
            ov_sum += prev_l
        else:
            break
    if ov_units:
        ov_units.reverse()
        ov_lens.reverse()
        return ov_units, ov_lens, ov_sum

    # Final unit (e.g., an 80-350 token paragraph) exceeded `cap`: split it into sentence/word
    # sub-units so consecutive chunks still get sentence-aligned overlap.
    tail_text = cur_units[-1]
    for sep in (_SEPARATORS[2], _SEPARATORS[3]):
        parts = [p.strip() for p in sep.split(tail_text) if p.strip()]
        if len(parts) <= 1:
            continue
        sub_units: list[str] = []
        sub_lens: list[int] = []
        sub_sum = 0
        for part in reversed(parts):
            p_len = count_tokens(part)
            if sub_sum + p_len <= cap:
                sub_units.append(part)
                sub_lens.append(p_len)
                sub_sum += p_len
            elif sub_units:
                break
            else:
                break
        if sub_units:
            sub_units.reverse()
            sub_lens.reverse()
            return sub_units, sub_lens, sub_sum
    return [], [], 0


def _pack_units(
    units: list[str],
    target_tokens: int,
    overlap_tokens: int,
    hard_cap_tokens: int,
    count_tokens: TokenCounter,
) -> list[str]:
    """Pack token-bounded units in O(L) using precomputed unit lengths plus cap verification."""
    unit_lens = [count_tokens(u) for u in units]
    chunks: list[str] = []
    cur_units: list[str] = []
    cur_lens: list[int] = []
    cur_sum = 0

    for unit, u_len in zip(units, unit_lens, strict=True):
        if not cur_units:
            cur_units, cur_lens, cur_sum = [unit], [u_len], u_len
            continue

        if cur_sum + u_len <= target_tokens and (
            cur_sum + u_len + len(cur_units) <= hard_cap_tokens
            or count_tokens(" ".join([*cur_units, unit])) <= hard_cap_tokens
        ):
            cur_units.append(unit)
            cur_lens.append(u_len)
            cur_sum += u_len
            continue

        chunks.append(" ".join(cur_units))
        ov_units, ov_lens, ov_sum = _tail_overlap_units(
            cur_units,
            cur_lens,
            overlap_tokens=overlap_tokens,
            max_overlap=hard_cap_tokens - u_len,
            count_tokens=count_tokens,
        )
        trial = [*ov_units, unit]
        if ov_units and count_tokens(" ".join(trial)) <= hard_cap_tokens:
            cur_units, cur_lens, cur_sum = trial, [*ov_lens, u_len], ov_sum + u_len
        else:
            cur_units, cur_lens, cur_sum = [unit], [u_len], u_len

    if cur_units:
        chunks.append(" ".join(cur_units))
    return chunks


def split_sections(
    sections: list[Section],
    doc_id: str,
    target_tokens: int,
    overlap_tokens: int,
    hard_cap_tokens: int,
    count_tokens: TokenCounter,
) -> list[ChunkDraft]:
    """Split document sections into token-bounded ChunkDrafts with SHA-256 hashes."""
    drafts: list[ChunkDraft] = []
    ordinal = 0
    for section in sections:
        units = _split_oversized(section.text, hard_cap_tokens, count_tokens)
        packed = _pack_units(units, target_tokens, overlap_tokens, hard_cap_tokens, count_tokens)
        for text in packed:
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            drafts.append(
                ChunkDraft(
                    doc_id=doc_id,
                    ordinal=ordinal,
                    locator=section.locator,
                    text=text,
                    text_sha256=digest,
                )
            )
            ordinal += 1
    return drafts
