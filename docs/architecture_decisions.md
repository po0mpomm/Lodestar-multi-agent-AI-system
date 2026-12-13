# Lodestar — Architecture Decision Records (ADRs)

> Documents the core technical choices behind Lodestar: what was selected, what was rejected, the tradeoffs accepted, and the concrete conditions that should trigger revisiting each decision.

---

## 1. Stack Overview

| Layer | Choice | Rejected Alternatives | Revisit Trigger |
|---|---|---|---|
| **Runtime** | Python 3.12 + `.venv` (`pyproject.toml` + `requirements.txt`) | Global `pip`, container-only setup | Containerized multi-service deployment |
| **Agent SDK** | **Agno** (`>=3.0.0`, `Agent` + `OpenRouter`) | LangGraph (`langchain-core` graph state machine for an acyclic 4-way branch) | Multi-turn cyclic workflows or human-in-the-loop interrupts |
| **Orchestration** | Custom Python `Coordinator` (rules → optional LLM classifier → dispatch) | Agno `Team(mode=route)` (spends 1 leader LLM call on every query) | Deterministic rule routing built into Agno |
| **LLM Provider** | OpenRouter (`google/gemma-4-31b-it:free` primary, `nvidia/nemotron-3-ultra-550b-a55b:free` fallback) | Paid APIs / local GPU models | Production SLA beyond free-tier rate limits |
| **Storage & Search** | Single **DuckDB** file (`FLOAT[384]` vectors + `fts` BM25 extension) | Qdrant/Milvus + separate BM25 service; DuckDB persisted HNSW (experimental) | Corpus > ~20,000 realistic chunks or warm p95 > 500 ms |
| **Hybrid Ranking** | Exact cosine + digit-preserving BM25 + **RRF** ($k=60$) + cosine threshold (`0.70`) | Weighted score sum; rank-only top-$k$ (cannot refuse unanswerable queries) | Labelled data justifying a cross-encoder reranker |
| **Embeddings** | Local **FastEmbed** (`BAAI/bge-small-en-v1.5`, 384-d ONNX on CPU) | Remote OpenRouter embeddings (consumes generation quota) | Domain-heavy terminology requiring larger embeddings |
| **Interface** | **Typer + Rich CLI** + **Agno AgentOS** (`lodestar serve` + local `/ui`) | Heavy JS/Node frontend build pipeline | Multi-tenant SaaS frontend with user accounts |

---

## 2. Algorithms & Complexity

| Component | Structure / Algorithm | Time Complexity | Engineering Purpose |
|---|---|---|---|
| **Incremental Ingestion** | Streamed 64 KB file SHA-256 + per-chunk `text_sha256` lookup + batch `IN` delete | $O(n)$ in chunks | Skips unchanged files; reuses unchanged chunk vectors even when chunk ordinals shift. |
| **Token-Aware Chunking** | Recursive split (heading → paragraph → sentence → word) + sentence-aligned tail overlap + binary-search fallback | $O(L)$ in text length | Guarantees every chunk stays within BGE's 512-token window while maintaining overlap across long paragraphs. |
| **Hybrid Fusion** | Hash map from `chunk_id` to $\sum \frac{1}{60 + \text{rank}}$ | $O(m)$, $m \le 40$ | Merges incomparable cosine and BM25 scales without sorting candidate lists. |
| **Top-$k$ Selection** | Bounded heap (`heapq.nsmallest` on `(-score, chunk_id)`) + SQL `LIMIT` | $O(m \log k)$ | Deterministic tie-breaking without full sorting. |
| **Query Cache** | `RLock`-guarded `OrderedDict` LRU (`capacity=256`) | $O(1)$ lookup/evict | Avoids repeated ONNX query embedding on recurring queries. |
| **Context Assembly** | Rank-first incremental run merging + cached per-run token counts + KMP suffix-prefix overlap dedup | $O(k \cdot W)$ | Prevents mega-run starvation, removes overlap duplication, preserves spanned locators, and strictly enforces `context_budget_tokens`. |
| **Safe Calculator** | Recursive Python `ast` whitelist evaluator (`Decimal`, bounded depth/exponent/magnitude) | $O(n)$ in AST nodes | Deterministic arithmetic with zero `eval()` exposure. |
| **Rule Router** | Precompiled regexes + per-document `frozenset` title token sets ($\ge 2$ token overlap) | $O(q)$ in query length | Zero-LLM routing for unambiguous queries without open-world false positives. |

---

## 3. Architecture Decision Records

### ADR-001: Python `Coordinator` + Agno Agents (Skipping LangGraph & Agno Team Route Mode)
- **Context:** Lodestar routes each query to one of four acyclic paths (`math`, `general`, `document`, `hybrid`) while operating under strict OpenRouter free-tier limits (20 RPM / 50 RPD).
- **Decision:** Keep orchestration in a plain Python `Coordinator` (`RuleRouter` → optional `LLMClassifier`) that dispatches to two isolated Agno `Agent` wrappers (`RetrieverAgent`, `GeneralAgent`).
- **Why not alternatives:** Agno `Team(mode=route)` spends a leader LLM call on every query (even `"What is 18% of 2,450?"`), and LangGraph adds a second orchestration framework (`langchain-core`) for a graph with no cycles or checkpoints.
- **Tradeoff:** Regex rules require disciplined regression testing to avoid open-world false positives; ambiguous queries abstain (`None`) cleanly to `LLMClassifier`, which falls back via a reachable single-token title hint if the model fails or returns low confidence.

### ADR-002: Single-File DuckDB Hybrid Store (Exact Cosine + Digit-Preserving BM25)
- **Context:** The system needs both semantic similarity and exact lexical matching (years like `2025`, percentages, acronyms like `SEV1` and `RPO`) without operating an external database daemon.
- **Decision:** Store `documents`, `chunks` (`FLOAT[384]`), `meta` (schema/model/chunk fingerprint), and DuckDB's `fts` BM25 index inside one `.duckdb` file. Use `ignore='(\\.|[^a-z0-9])+'` so digits stay searchable, wrap `match_bm25` in a subquery for DuckDB 2.x compatibility, and open `ingest` read-write while `ask`/`chat` reuse a synchronized lazy read-only connection.
- **Tradeoff:** Exact linear scan + BM25 measures **279.8 ms p50 / 289.6 ms p95** on 10,000 realistic ~280-word chunks (30 MB DB) and will cross 500 ms around ~18k–20k chunks; FTS rebuild takes ~7.3 s at 10k chunks. Schema/model changes trigger a clean transactional auto-rebuild via `SCHEMA_VERSION` without migrations.

### ADR-003: Reciprocal Rank Fusion + Calibrated Cosine Threshold
- **Context:** Cosine similarity and BM25 scores live on different scales, and rank-only top-$k$ retrieval always returns results—making it impossible to tell when the corpus does not cover a question.
- **Decision:** Merge top-20 vector and top-20 BM25 candidates with RRF ($k=60$), fetch cosine scores for the candidate union, and filter below a calibrated threshold (`0.70` default).
- **Empirical Calibration (`evals/tune.py`, 30 queries across 7 docs / 27 chunks):**
  - `0.70` (default): **Hit@5 = 1.000, MRR = 1.000, Refusal = 0.875 (7/8), F1 = 0.9333**
  - `0.71` (max-F1): **Hit@5 = 0.955, MRR = 0.955, Refusal = 1.000 (8/8), F1 = 0.9767**
- **Tradeoff:** `BAAI/bge-small-en-v1.5` clusters same-domain queries tightly around `[0.68, 0.72]`, leaving a narrow operating margin until a cross-encoder reranker is added.

### ADR-004: Local FastEmbed Embeddings & Untruncated Token Accounting
- **Context:** Remote embedding APIs burn free generation quota and prevent offline ingestion. In addition, FastEmbed enables `max_length=512` truncation directly on its internal WordPiece tokenizer, which would silently cap token counts at `512` when enforcing a `2,000`-token context budget.
- **Decision:** Wrap `FastEmbed` (`BAAI/bge-small-en-v1.5`) behind an `Embedder` Protocol (with `FakeEmbedder` for deterministic offline CI). On lazy load (under a lock), clone the WordPiece tokenizer with `no_truncation()` and `no_padding()` for `count_tokens()`, while keeping the model's internal 512-token embedding tokenizer untouched; cap `chunk_hard_cap_tokens` at `510` to reserve `[CLS]`/`[SEP]`.
- **Tradeoff:** First-run ONNX download (~130 MB) and cold single-shot load (~500 ms), eliminated across turns in warm `chat`/`eval` sessions.

### ADR-005: `ContextVar` `RequestLedger` & Typed Hybrid Handoff Isolation
- **Context:** Relying on an agent framework's internal message format to extract retrieved chunks or tool traces is brittle across SDK upgrades and risks leaking ungrounded prose between agents.
- **Decision:** Bind a fresh `RequestLedger` per query via `contextvars.ContextVar`. Every tool invocation is wrapped by `_traced()` to record `ToolCall` metrics, `RetrievedChunk`s, and any fatal infrastructure error (`IndexEmptyError`, `DatabaseLockError`, `ExtensionError`). On `hybrid` queries, `RetrieverAgent` emits a Pydantic `Handoff` whose `Fact.chunk_id`s are verified against `RequestLedger`, and `GeneralAgent` receives **only** that JSON object.
- **Why it matters:** Also immunizes Lodestar against Agno `3.3.3`'s `FunctionCall._execute`, which catches tool exceptions internally—`Coordinator` checks both DB readiness before dispatch and `ledger.fatal_error` immediately after agent execution.

### ADR-006: Rank-First Incremental Context Packing & KMP Overlap Deduplication
- **Context:** Merging adjacent chunks in ordinal order *before* budget selection can create oversized runs that drop the top-ranked chunk or starve the bin-packer; naive concatenation duplicates chunk overlaps; and re-tokenizing full merged passages inside a loop scales as $O(k^2)$.
- **Decision:** Iterate chunks in rank order, deduplicating `chunk_id`s, incrementally merging adjacent ordinals (left, right, or bridging runs) using linear-time KMP suffix-prefix matching (`merge_overlapping`), caching token counts per run, and preserving spanned locators (`page 1 .. page 5`).
- **Measured Result:** 10 × 350-word chunks with real `FastEmbedder` execute in **45.1 ms** while strictly enforcing `<= 2,000` tokens.

### ADR-007: Defense-in-Depth Guardrails
- **Untrusted Document Isolation:** Both `search_documents` and `lookup_document` return **only** `<document_evidence>`-delimited, tag-neutralised context blocks to the LLM (never raw unescaped chunk arrays); XML attributes (`source`, `locator`, `chunk_ids`) are escaped via `html.escape(..., quote=True)`.
- **Grounding & Refusal Integrity:** `grounded=True` on `Route.DOCUMENT` requires a successful document tool call plus either a verified `[chunk_id]` citation or an explicit refusal phrase; truthful empty-`facts` refusals on `Route.HYBRID` short-circuit with `agents=["retriever"]` and never fall back to regex number scraping.
- **Safe Arithmetic & I/O:** `calculator` evaluates an AST whitelist using `Decimal` with strict depth/length/exponent/magnitude/complex-power guards; `lookup_document` blocks traversal while supporting exact indexed relative POSIX paths (`2025/report.txt`); SQL `LIKE` wildcards are escaped; ingestion rejects symlinks escaping the target root, skips 0-chunk ghost files, and rebuilds FTS inside `finally`.
- **CLI & Logging:** Dynamic strings are Rich-escaped (`MarkupError`-proof); `Settings()` validation errors surface cleanly as `ConfigError`; `routing_log.py` uses `FileLock` rotation and redacts `sk-`, `Bearer`, `api_key=`, `ghp_`, and `AIza` tokens.

### ADR-008: Free-Tier LLM Resilience (`AgnoRunner`)
- **Context:** OpenRouter free models exhibit intermittent upstream 429s, varying `response_format` support across models, and occasional blank completions when reasoning models exhaust output tokens. Furthermore, Agno `3.3.3` swallows upstream HTTP errors into `RunOutput(status=RunStatus.error)` rather than raising.
- **Decision:** Build `AgnoRunner` with:
  1. `TokenBucket` (15 RPM) and `FileLock`-protected persisted `DailyBudget` (pre-checked before calls, charged on completed assistant turns so 429s never waste quota; `eval --live` targets the real `logs/` state directory).
  2. Explicit `_run_error_detail()` interception + ref-counted thread-safe `_quiet_agno_logger()`.
  3. Same-model prompt-JSON fallback on native `output_schema` failure (including Agno's ambiguous `"Provider returned error"`), caching `_no_native_schema` only on real API rejections (never on transient `ValidationError`).
  4. Persisted, `FileLock`-merged 5-minute model cooldown (`logs/model_cooldown.json`) refreshed mid-session, plus immediate failover on blank text completions (`content=""`).

### ADR-009: Agno AgentOS Server & Zero-Build Local Web UI (`lodestar serve`)
- **Context:** The system needs an interactive UI option compatible with Agno AgentOS (`https://os.agno.com`) without duplicating orchestration logic, breaking multi-agent tool isolation, or pulling a Node/React build toolchain or unused heavy extras (`sqlalchemy`, `opentelemetry`, `fastmcp`).
- **Decision:** Extract shared runtime wiring into `lodestar.coordinator.factory` (`build_runtime` / `open_runtime`) and mount `lodestar.server` directly under `lodestar.cli` in the `import-linter` hierarchy. Register the two strictly isolated Agno agents (`retriever-agent`, `general-agent`) plus a `lodestar-coordinator` Agno `Workflow` inside `AgentOS(telemetry=False)`, alongside a typed `POST /api/ask` endpoint and a single static, CSP-hardened, `textContent`-only `GET /ui` page using minimal dependencies (`fastapi`, `uvicorn`, `python-multipart`).
- **Performance & Safety:** A single FastAPI lifespan keeps `FastEmbedder`, read-only DuckDB + FTS, and the 256-entry LRU query cache warm across requests; synchronous retrieval/LLM work runs off the event loop via `asyncio.to_thread`; server binds strictly to `127.0.0.1:7777` by default; `LodestarError` subclasses map cleanly to `400`/`404`/`429`/`502`/`503` without exposing tracebacks or secrets.
