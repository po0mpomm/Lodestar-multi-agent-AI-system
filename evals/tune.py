"""Offline retrieval evaluation, cosine threshold sweep, and ablation report."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

from lodestar.config import Settings
from lodestar.ingestion.pipeline import ingest_directory
from lodestar.retrieval.embedder import FastEmbedder
from lodestar.retrieval.search import HybridRetriever, SearchMode
from lodestar.schemas import RetrievedChunk


@dataclass(frozen=True, slots=True)
class RetrievalCase:
    query: str
    answerable: bool
    gold_source: str | None
    gold_locator: str | None
    gold_substring: str | None


def load_retrieval_set(path: Path) -> list[RetrievalCase]:
    cases: list[RetrievalCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        cases.append(RetrievalCase(**raw))
    return cases


def _is_gold(chunk: RetrievedChunk, case: RetrievalCase) -> bool:
    return (
        (not case.gold_source or chunk.source == case.gold_source)
        and (not case.gold_locator or case.gold_locator.lower() in chunk.locator.lower())
        and (not case.gold_substring or case.gold_substring.lower() in chunk.text.lower())
    )


def evaluate_mode(
    retriever: HybridRetriever,
    cases: list[RetrievalCase],
    *,
    mode: SearchMode,
    apply_threshold: bool,
    threshold: float | None = None,
) -> dict[str, float]:
    ans_cases = [c for c in cases if c.answerable]
    unans_cases = [c for c in cases if not c.answerable]

    hits = 0
    mrr_sum = 0.0
    for case in ans_cases:
        res = retriever.search(
            case.query,
            mode=mode,
            apply_threshold=apply_threshold,
            threshold_override=threshold,
        )
        for rank, chunk in enumerate(res.chunks, start=1):
            if _is_gold(chunk, case):
                hits += 1
                mrr_sum += 1.0 / rank
                break

    refused = 0
    for case in unans_cases:
        res = retriever.search(
            case.query,
            mode=mode,
            apply_threshold=apply_threshold,
            threshold_override=threshold,
        )
        if not res.chunks:
            refused += 1

    hit_at_5 = hits / len(ans_cases) if ans_cases else 0.0
    mrr = mrr_sum / len(ans_cases) if ans_cases else 0.0
    refusal_acc = refused / len(unans_cases) if unans_cases else 0.0
    return {"hit_at_5": hit_at_5, "mrr": mrr, "refusal_acc": refusal_acc}


def main() -> None:
    cases = load_retrieval_set(Path("evals/retrieval_set.jsonl"))
    embedder = FastEmbedder()

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "eval.duckdb"
        settings = Settings(db_path=db_path)
        ingest_directory(Path("data"), settings, embedder)
        with HybridRetriever(settings, embedder) as retriever:
            # Sweep cosine threshold on hybrid mode (0.25 .. 0.83)
            best_thr = 0.35
            best_f1 = -1.0
            for step in range(25, 85, 2):
                thr = step / 100.0
                m = evaluate_mode(
                    retriever, cases, mode="hybrid", apply_threshold=True, threshold=thr
                )
                prec_like = m["hit_at_5"]
                rec_like = m["refusal_acc"]
                f1 = (
                    (2 * prec_like * rec_like / (prec_like + rec_like))
                    if (prec_like + rec_like)
                    else 0.0
                )
                if f1 > best_f1:
                    best_f1 = f1
                    best_thr = thr

            ablation = {
                "vector_only": evaluate_mode(
                    retriever, cases, mode="vector", apply_threshold=False
                ),
                "bm25_only": evaluate_mode(retriever, cases, mode="bm25", apply_threshold=False),
                "hybrid_no_threshold": evaluate_mode(
                    retriever, cases, mode="hybrid", apply_threshold=False
                ),
                "hybrid_with_threshold": evaluate_mode(
                    retriever, cases, mode="hybrid", apply_threshold=True, threshold=best_thr
                ),
            }

        out = {"best_threshold": best_thr, "best_f1": round(best_f1, 4), "ablation": ablation}
        out_path = Path("evals/results/threshold.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
