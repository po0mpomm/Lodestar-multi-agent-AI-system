"""Benchmark hybrid retrieval latency on 10,000 synthetic chunks (target < 500 ms warm)."""

from __future__ import annotations

import math
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

from lodestar.config import Settings
from lodestar.retrieval.embedder import Embedder, FakeEmbedder, FastEmbedder
from lodestar.retrieval.search import HybridRetriever
from lodestar.retrieval.store import (
    ensure_schema,
    open_connection,
    rebuild_fts_index,
    replace_document,
)
from lodestar.schemas import ChunkDraft

P95_BUDGET_MS = 500.0


def _random_unit_vec(rng: random.Random, dim: int) -> list[float]:
    raw = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [x / norm for x in raw]


def run_benchmark(
    num_chunks: int = 10_000, trials: int = 10, *, use_real_embedder: bool = False
) -> None:
    rng = random.Random(42)
    embedder: Embedder = FastEmbedder() if use_real_embedder else FakeEmbedder(dim=384)
    if use_real_embedder:
        # Warm up ONNX model once outside timed query loop (measures warm session latency).
        embedder.embed_query("warmup")

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "bench.duckdb"
        settings = Settings(db_path=db_path, cosine_threshold=-1.0)

        label = "FastEmbedder" if use_real_embedder else "FakeEmbedder"
        print(f"Generating {num_chunks} synthetic chunks (embedder={label})...")
        with open_connection(db_path, read_only=False) as con:
            ensure_schema(
                con,
                embedding_model=settings.embedding_model,
                embedding_dim=settings.embedding_dim,
                chunk_target=settings.chunk_target_tokens,
                chunk_overlap=settings.chunk_overlap_tokens,
            )
            chunks_per_doc = 500
            for doc_idx in range(num_chunks // chunks_per_doc):
                doc_id = f"doc{doc_idx:04d}0000"
                drafts = [
                    ChunkDraft(
                        doc_id=doc_id,
                        ordinal=j,
                        locator=f"page {j + 1}",
                        text=(
                            f"Synthetic topic{doc_idx} metric {doc_idx * 1000 + j} "
                            f"alpha{j % 50} revenue 2025."
                        ),
                        text_sha256=f"hash_{doc_idx}_{j}",
                    )
                    for j in range(chunks_per_doc)
                ]
                vecs = [_random_unit_vec(rng, 384) for _ in range(chunks_per_doc)]
                replace_document(
                    con,
                    doc_id=doc_id,
                    path=f"bench_{doc_idx}.txt",
                    sha256=f"fhash_{doc_idx}",
                    title=f"Bench Doc {doc_idx}",
                    chunks=drafts,
                    embeddings=vecs,
                )
            rebuild_fts_index(con)

        latencies_ms: list[float] = []
        with HybridRetriever(settings, embedder) as retriever:
            # Warm DuckDB + FTS connection once before measuring steady-state queries.
            retriever.search("warmup query")
            for i in range(trials):
                t0 = time.perf_counter()
                res = retriever.search(f"topic{i % 20} alpha{i % 50} revenue 2025")
                latencies_ms.append((time.perf_counter() - t0) * 1000)
                assert len(res.chunks) > 0

        latencies_ms.sort()
        p50 = statistics.median(latencies_ms)
        p95 = latencies_ms[int(0.95 * (len(latencies_ms) - 1))]
        print(f"10k chunks warm latency ({label}) -> p50: {p50:.1f} ms, p95: {p95:.1f} ms")
        assert p95 < P95_BUDGET_MS, f"Exceeded {P95_BUDGET_MS:.0f} ms target: p95={p95:.1f} ms"


if __name__ == "__main__":
    run_benchmark(use_real_embedder="--real-embedder" in sys.argv)
