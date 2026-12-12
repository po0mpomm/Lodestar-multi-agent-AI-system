"""Unit tests for FastEmbedder dimension validation and untruncated token counting."""

from __future__ import annotations

import pytest

from lodestar.errors import ConfigError
from lodestar.retrieval.context import assemble_context
from lodestar.retrieval.embedder import FastEmbedder
from lodestar.schemas import RetrievedChunk


def test_fastembedder_rejects_mismatched_dimensions() -> None:
    embedder = FastEmbedder(dim=384)
    with pytest.raises(ConfigError):
        embedder._check_dim([0.0] * 768)


def test_fastembedder_count_tokens_untruncated_and_enforces_context_budget() -> None:
    embedder = FastEmbedder()
    assert embedder.count_tokens("revenue " * 600) == 600
    assert embedder.count_tokens("revenue " * 2000) == 2000
    # Internal embedding tokenizer retains 512 truncation while count tokenizer is untruncated.
    assert embedder._ensure_loaded().model.tokenizer.truncation["max_length"] == 512

    words = (
        "revenue",
        "margin",
        "budget",
        "profit",
        "growth",
        "policy",
        "backup",
        "audit",
        "cluster",
        "storage",
    )
    chunks = [
        RetrievedChunk(
            chunk_id=f"a1b2c3d4e5f6:{i}",
            doc_id="a1b2c3d4e5f6",
            source="rep.pdf",
            locator=f"page {i + 1}",
            text=" ".join(words[i] for _ in range(350)),
            cosine_score=0.85,
            rrf_score=0.03 - i * 0.001,
        )
        for i in range(10)
    ]
    packed = assemble_context(chunks, budget_tokens=2000, count_tokens=embedder.count_tokens)
    total_tokens = sum(embedder.count_tokens(p.text) for p in packed)
    assert total_tokens <= 2000
    assert sum(len(p.chunk_ids) for p in packed) == 5
    assert packed[0].locator == "page 1 .. page 5"
