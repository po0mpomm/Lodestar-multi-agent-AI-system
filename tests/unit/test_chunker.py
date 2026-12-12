"""Unit and property-based tests for the token-aware chunker."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from lodestar.ingestion.chunker import split_sections
from lodestar.schemas import Section


def _word_count(text: str) -> int:
    return len(text.split())


def test_chunker_preserves_locator_and_overlap() -> None:
    sentences = [f"Sentence number {i} has five words." for i in range(1, 25)]
    sec = Section(locator="page 2", text=" ".join(sentences))
    chunks = split_sections(
        [sec],
        doc_id="doc1",
        target_tokens=30,
        overlap_tokens=10,
        hard_cap_tokens=40,
        count_tokens=_word_count,
    )
    assert len(chunks) > 2
    assert all(c.locator == "page 2" for c in chunks)
    assert all(_word_count(c.text) <= 40 for c in chunks)
    # Consecutive chunks should share at least one overlapping sentence
    assert any(w in chunks[1].text for w in chunks[0].text.split()[-6:])


def test_chunker_handles_single_giant_token() -> None:
    giant = "x" * 200
    sec = Section(locator="body", text=giant)
    # Character-level counter to force binary-search split
    chunks = split_sections(
        [sec],
        doc_id="doc1",
        target_tokens=30,
        overlap_tokens=0,
        hard_cap_tokens=40,
        count_tokens=len,
    )
    assert len(chunks) == 5
    assert "".join(c.text for c in chunks) == giant
    assert all(len(c.text) <= 40 for c in chunks)


@given(
    text=st.text(
        alphabet=st.characters(whitelist_categories=("L", "N", "Zs", "Po")),
        min_size=1,
        max_size=600,
    )
)
@settings(max_examples=40)
def test_chunker_never_exceeds_hard_cap(text: str) -> None:
    sec = Section(locator="sec", text=text)
    chunks_a = split_sections(
        [sec],
        doc_id="d",
        target_tokens=20,
        overlap_tokens=5,
        hard_cap_tokens=25,
        count_tokens=_word_count,
    )
    chunks_b = split_sections(
        [sec],
        doc_id="d",
        target_tokens=20,
        overlap_tokens=5,
        hard_cap_tokens=25,
        count_tokens=_word_count,
    )
    assert chunks_a == chunks_b
    assert all(_word_count(c.text) <= 25 for c in chunks_a)


def test_chunker_sentence_overlap_across_long_paragraphs() -> None:
    sentence = " ".join(f"word{k}" for k in range(14)) + "."
    paragraphs = "\n\n".join(" ".join(f"p{p}s{s} {sentence}" for s in range(10)) for p in range(4))
    drafts = split_sections(
        [Section(locator="body", text=paragraphs)],
        "doc1",
        target_tokens=400,
        overlap_tokens=60,
        hard_cap_tokens=480,
        count_tokens=_word_count,
    )
    assert len(drafts) >= 2
    assert set(drafts[0].text.split()) & set(drafts[1].text.split())
