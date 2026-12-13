# Lodestar — Multi-Agent AI Research Assistant

Lodestar is a multi-agent research assistant built with **Agno** (SDK + **AgentOS**), **OpenRouter**, **DuckDB**, and **FastEmbed**. It routes each query to the right specialist path—general reasoning, safe AST arithmetic, hybrid document retrieval, or a two-step typed hand-off—and renders every response with the handling agent(s), route rationale, and retrieved evidence chunks via either the Rich CLI or the local Agno AgentOS UI (`lodestar serve`).

---

## 1. Headline Evaluation Results (Live OpenRouter + Offline Retrieval)

### Live End-to-End Evaluation (`lodestar eval --live`, 10 PRD Queries)

Measured live against OpenRouter (`google/gemma-4-31b-it:free` primary with automatic failover + persisted 5-min circuit breaker to `nvidia/nemotron-3-ultra-550b-a55b:free`), covering 4 document, 2 math, 2 general (including mock web search), 1 hybrid two-step, and 1 unanswerable refusal query:

| Metric | Target | Measured Live |
|---|---|---|
| **Routing accuracy (10 queries)** | ≥ 9 / 10 | **10 / 10 (100%)** |
| **Unneeded RAG on math/general** | 0 | **0** |
| **Hit@5 (document & hybrid queries)** | ≥ 90% | **100%** |
| **MRR (live E2E)** | — | **1.000** |
| **Refusal accuracy (unanswerable)** | — | **100% (1 / 1)** |
| **Numeric exactness** | — | **100% (3 / 3)** |
| **Fact substring accuracy** | — | **100%** |
| **Avg model requests / query** | ≤ 3 typical | **3.1** (includes upstream 429 failovers on primary model) |
| **End-to-end latency (live LLM)** | — | **p50: 7.87 s, p95: 15.05 s (max: 18.92 s)** |

*(Note: 9 of the 10 E2E queries match `RuleRouter` directly and 1 exercised `LLMClassifier`. Running `lodestar eval --live` writes the full per-query JSON report locally to `evals/results/e2e_live.json`.)*

### Local Retrieval & Performance Benchmarks (0 LLM Calls)

| Metric | Target | Measured |
|---|---|---|
| **Hit@5 (30-query retrieval set, 7 docs / 27 chunks)** | ≥ 90% | **100%** at `0.70` (**95.5%** at `0.71` max-F1) |
| **MRR (hybrid + threshold `0.70`)** | — | **1.000** (`0.955` at `0.71`) |
| **Refusal accuracy (8 unanswerable queries)** | — | **87.5% (7 / 8)** at `0.70` (**100% (8 / 8)** at `0.71`, F1 `0.9767`) |
| **10,000-chunk warm retrieval (realistic ~280-word chunks, `FastEmbedder`)** | < 500 ms | **p50: 279.8 ms, p95: 289.6 ms** (`241.9 ms` p50 on 10-word synthetic bench) |
| **Cold single-shot `lodestar ask` first search** | — | **~935 ms** (~500 ms ONNX load + ~427 ms DuckDB `LOAD fts`) |

---

## 2. Architecture

```mermaid
flowchart TD
    CLI["CLI (Typer + Rich)"] --> Coord["Coordinator"]
    UI["Agno AgentOS & Local /ui (lodestar serve)"] --> Coord
    Coord -->|"O(q) regex + title frozenset"| Rules{"RuleRouter"}
    Rules -->|"Unambiguous (0 LLM calls)"| Dispatch["Route Dispatch"]
    Rules -->|"Ambiguous (None)"| Clf["LLM Classifier (1 call, Pydantic)"]
    Clf --> Dispatch

    Dispatch -->|"math / general"| Gen["General Agent (Agno)"]
    Dispatch -->|"document"| Ret["Retriever Agent (Agno)"]
    Dispatch -->|"hybrid (2-step)"| Ret
    Ret -->|"Typed Handoff JSON only"| Gen

    Gen --> Calc["calculator (AST, no eval)"]
    Gen --> Web["web_search (mock fixture)"]
    Ret --> Search["search_documents (Hybrid RRF)"]
    Ret --> Lookup["lookup_document (indexed only)"]

    Search --> Store[("DuckDB: FLOAT[384] + FTS BM25")]
    Lookup --> Store
    Coord --> Log["JSONL Routing Log"]
```

**Real multi-agent separation:**
- `RetrieverAgent` has **only** `[search_documents, lookup_document]`.
- `GeneralAgent` has **only** `[calculator, web_search]`.
- On `hybrid` queries, `GeneralAgent` receives **only** the typed `Handoff` Pydantic JSON—never free-text prose from `RetrieverAgent`.
- All `chunks` and `tool_calls` in `AssistantResponse` come from a per-request `ContextVar` `RequestLedger`, never parsed from LLM text.

---

## 3. Worked Examples (Real Captured Live Outputs — One Per Route)

### Route 1: `math` (zero retrieval)
```text
$ lodestar ask "What is 18% of 2,450?" --trace
Answer (grounded): 18% of 2,450 is **441**.
Routing & Execution: Agents: general | Route: math (rule: pure arithmetic or percentage expression)
Retrieved Chunks: none (retrieval skipped or no match).
Tool Calls Trace: calculator({'expression': '18% of 2450'}) -> ok (0 ms)
```

### Route 2: `general` (zero retrieval)
```text
$ lodestar ask "Hello! Who are you?" --trace
Answer (grounded): I'm the General Agent for Lodestar. How can I help you today?
Routing & Execution: Agents: general | Route: general (rule: greeting/conversational)
Retrieved Chunks: none (retrieval skipped or no match).
Tool Calls Trace: No tools called
```

### Route 3: `document` (hybrid RAG + verified `[chunk_id]` citations)
```text
$ lodestar ask "What does the report say about FY2025 revenue?" --trace
Answer (grounded):
  Total Annual Revenue: $48.0 million USD — a 20% increase from $40.0 million in FY2024 [62a0968481db:0].
  Recurring software subscriptions accounted for 82% of total revenue ($39.36 million) [62a0968481db:0].
  Q1–Q4 2025: $10.5M, $11.4M, $12.6M, $13.5M [62a0968481db:1].
  FY2026 outlook: 15–18% growth, targeting $55.2–56.6 million [62a0968481db:2].
Routing & Execution: Agents: retriever | Route: document (rule: explicit document or title reference)
Retrieved Chunks (3):
  62a0968481db:0 | q4_annual_report_2025.pdf | page 1 | cosine 0.792 | RRF 0.0328
  62a0968481db:1 | q4_annual_report_2025.pdf | page 2 | cosine 0.733 | RRF 0.0320
  62a0968481db:2 | q4_annual_report_2025.pdf | page 3 | cosine 0.768 | RRF 0.0318
Tool Calls Trace: search_documents({'query': 'FY2025 revenue', 'top_k': 10}) -> ok (935 ms)
```

### Route 4: `hybrid` (Retriever → typed `Handoff` → General + `calculator`)
```text
$ lodestar ask "Take the FY2025 annual revenue in the report and project 12% growth." --trace
Answer (grounded):
  Based on the FY2025 annual revenue of 48.0 million USD [62a0968481db:0], a projected 12% growth
  would result in 53.76 million USD.
Routing & Execution: Agents: retriever, general | Route: hybrid (rule: document reference + calculation signal)
Retrieved Chunks (3): 62a0968481db:0 (page 1, cosine 0.780), 62a0968481db:1 (page 2), 62a0968481db:2 (page 3)
Tool Calls Trace:
  1. search_documents({'query': 'FY2025 annual revenue', 'top_k': 10}) -> ok (960 ms)
  2. calculator({'expression': '48.0 * 1.12'}) -> ok (0 ms)
```

---

## 4. Design Decisions

| Decision | Chosen | Rejected | Reason | Revisit When |
|---|---|---|---|---|
| **Orchestration** | Python `Coordinator` + Agno `Agent`s | LangGraph / Agno `Team(route)` | Avoids mixing two orchestration frameworks and saves 1 leader LLM call per query via `RuleRouter`. | Routes gain retry loops, cycles, or human-in-the-loop pauses. |
| **Vector + Keyword Store** | Single DuckDB file (`FLOAT[384]` + `fts` BM25) | Qdrant / Milvus + separate BM25 | Brief requires DuckDB; one file, one transaction, 279.8 ms p50 at 10k realistic chunks (warm session). | Corpus > ~20,000 chunks or warm latency > 500 ms. |
| **Score Merging** | Reciprocal Rank Fusion ($k=60$) | Weighted score sum | Cosine and BM25 sit on incomparable scales; RRF fuses ranks in $O(m)$. | Labelled tuning shows learned weights win. |
| **Irrelevance Detection** | Union cosine threshold (`0.70`) | Rank-only top-k | Rank-only always returns chunks; thresholding lets Lodestar refuse unanswerable queries. | Adding a cross-encoder reranker. |
| **Embeddings** | Local FastEmbed (`BAAI/bge-small-en-v1.5`) | OpenRouter embeddings | Preserves free API quota for generation and enables offline ingestion. | Domain jargon requires larger embeddings. |
| **Resilience** | `TokenBucket` + atomic `DailyBudget` + Agno `RunStatus.error` failover + persisted 5-min circuit breaker | Raw single-model call | Free-tier upstream providers intermittently 429 (`"Provider returned error"`); quiet failover + persisted cooldown keeps single-shot `ask` fast and clean. | Moving to paid SLA endpoints. |
| **Interface** | Typer + Rich CLI + Agno AgentOS (`lodestar serve`, `/ui`, `/docs`) | Heavy React/Node frontend | CLI is fast and snapshot-testable; AgentOS exposes isolated Agno agents, the Coordinator workflow (`os.agno.com`), and a zero-build XSS-safe `/ui` page over one warm runtime. | Multi-user auth / external web app deployment. |

See [docs/architecture_decisions.md](docs/architecture_decisions.md) for the full Architecture Decision Records (ADR-001 to ADR-009).

---

## 5. Tradeoffs, Privacy & Known Limits

- **Privacy notice (important):** Free-tier OpenRouter providers may log prompts and retrieved excerpts. **Only index and send non-sensitive documents** when running against free endpoints. The CLI displays the same notice on every `ask` and `chat` session.
- **OpenRouter free-tier limits** (20 RPM / 50 RPD without \$10 credit): mitigated with `RuleRouter`, `TokenBucket` (15 RPM), persisted `FileLock`-protected `DailyBudget` (only counts completed calls, not failed 429s), quiet failover + merged persisted 5-minute cooldown, and stubbed CI tests.
- **Cold-start vs warm retrieval:** Single-shot `lodestar ask` pays ~935 ms on its first document search (~500 ms ONNX model load + ~427 ms DuckDB `LOAD fts`). Warm sessions (`lodestar chat` / `eval`) run in <15 ms on 27 chunks and **279.8 ms p50 / 289.6 ms p95** on 10,000 realistic ~280-word chunks with real `FastEmbedder` (FTS rebuild takes ~7.3 s at 10k realistic chunks).
- **Linear scan ceiling & cosine threshold margin:** Exact cosine + BM25 scales linearly and will breach 500 ms around ~18,000–20,000 realistic chunks. In addition, `BAAI/bge-small-en-v1.5` clusters in-domain queries tightly around `[0.68, 0.74]`, so the global cosine threshold (`0.70` default; `0.71` max-F1) has a narrow operating window until a cross-encoder reranker is added.
- **Sample corpus scope:** The 7 sample documents (27 chunks, including multi-chunk overlap in `engineering_handbook.txt`) are clean synthetic files; complex real-world multi-column/table PDFs and scanned PDFs need layout-aware parsing / OCR.
- **No conversation memory across queries:** each `ask` or `chat` turn is independent.
- **Prompt injection defense:** both `search_documents` and `lookup_document` return ONLY `<document_evidence>`-delimited, tag-neutralised context blocks to the LLM (never raw unescaped chunk arrays), tool execution + explicit refusal checks are required for `grounded=True`, hybrid `Handoff` chunk IDs are verified against `RequestLedger`, and invalid `[chunk_id]` citations are stripped post-generation—reducing risk without claiming complete immunity.

---

## 6. Evaluation Method & Ablation

Two datasets separate cheap offline tuning from live end-to-end verification:
1. **`evals/retrieval_set.jsonl`** (22 answerable + 8 unanswerable queries across 7 documents / 27 chunks): runs offline with `FastEmbedder` (`python evals/tune.py`) to sweep `cosine_threshold` (`0.25`–`0.83`) and produce the ablation below:

| Mode | Hit@5 | MRR | Refusal Accuracy |
|---|---:|---:|---:|
| Vector only | 1.000 | 0.955 | 0.000 |
| BM25 only | 1.000 | 0.977 | 0.000 |
| Hybrid (no threshold) | 1.000 | 0.977 | 0.000 |
| Hybrid + threshold (`0.70`, default) | 1.000 | 1.000 | 0.875 |
| **Hybrid + threshold (`0.71`, max-F1 `0.9767`)** | **0.955** | **0.955** | **1.000** |

2. **`evals/e2e_set.jsonl`** (10 PRD queries): runs via `lodestar eval` (stubbed for CI) or `lodestar eval --live` (OpenRouter, cached to `evals/results/e2e_live.json`).

---

## 7. Setup & Run Commands

### macOS / Linux

```bash
# 1. Create Python 3.12 virtual environment and install pinned dependencies
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e ".[dev]"

# 2. Configure API key (for live queries — use non-sensitive documents only)
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY=...

# 3. Ingest sample documents and run queries
.venv/bin/lodestar ingest data/
.venv/bin/lodestar ask "What is 18% of 2,450?" --trace
.venv/bin/lodestar ask "What does the report say about FY2025 revenue?" --trace
.venv/bin/lodestar ask "Take the FY2025 annual revenue in the report and project 12% growth." --trace
.venv/bin/lodestar doctor

# 4. (Optional) Start Agno AgentOS + Local Browser UI
.venv/bin/lodestar serve
# Open http://127.0.0.1:7777/ui (local UI), http://127.0.0.1:7777/docs (OpenAPI),
# or connect https://os.agno.com to http://127.0.0.1:7777
```

### Windows (PowerShell)

```powershell
# 1. Create Python 3.12 virtual environment and install pinned dependencies
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install -e ".[dev]"

# 2. Configure API key (for live queries — use non-sensitive documents only)
copy .env.example .env
# Edit .env and set OPENROUTER_API_KEY=...

# 3. Ingest sample documents and run queries
.venv\Scripts\lodestar ingest data/
.venv\Scripts\lodestar ask "What is 18% of 2,450?" --trace
.venv\Scripts\lodestar ask "What does the report say about FY2025 revenue?" --trace
.venv\Scripts\lodestar ask "Take the FY2025 annual revenue in the report and project 12% growth." --trace
.venv\Scripts\lodestar doctor

# 4. (Optional) Start Agno AgentOS + Local Browser UI
.venv\Scripts\lodestar serve
# Open http://127.0.0.1:7777/ui (local UI), http://127.0.0.1:7777/docs (OpenAPI),
# or connect https://os.agno.com to http://127.0.0.1:7777
```

---

## 8. Repository Tour

```text
lodestar/
  src/lodestar/
    config.py           Typed Pydantic settings (env + .env)
    schemas.py          Frozen contracts (Route, Handoff, AssistantResponse)
    errors.py           Domain error hierarchy
    ledger.py           ContextVar per-request evidence & tool-call ledger
    routing_log.py      Thread-safe, secret-redacting, rotating JSONL log
    ingestion/          Loaders (.pdf/.md/.txt), O(L) chunker, SHA-256 pipeline
    retrieval/          FastEmbedder, DuckDB store, RRF fusion, LRU cache, KMP context merge
    tools/              AST calculator, document search/lookup, cached mock web search, registry
    agents/             Prompts, AgnoRunner (circuit breaker + failover), Retriever & General agents
    coordinator/        RuleRouter, LLMClassifier, Coordinator, shared runtime factory
    evaluation.py       Labelled end-to-end evaluation (stub or live)
    testing.py          Deterministic stub runner for offline tests
    server.py           Agno AgentOS server, Coordinator workflow, typed /api/ask, and /ui
    static/ui.html      Zero-build, XSS-safe local browser UI (CSP-hardened)
    cli.py              Typer + Rich CLI (ingest, ask, chat, serve, doctor, eval)
  data/                 7 sample documents + mock_web.json
  evals/                retrieval_set.jsonl, tune.py, e2e_set.jsonl, run_eval.py
  bench/                10,000-chunk retrieval latency benchmark
  tests/
    unit/               Unit & Hypothesis property tests (chunker, loaders, embedder, fusion, context, tools, routing, log)
    integration/        End-to-end DuckDB ingestion, retrieval, Coordinator, and CLI tests
    fault/              Budget, retry, failover, circuit-breaker, and DB-lock resilience tests
  docs/                 PRD, TRD, and Architecture Decision Records (ADRs)
```

---

## 9. What I Would Do Next

- Add a lightweight **cross-encoder reranker** behind a config flag if corpus size grows past 10k chunks or cosine score separation narrows.
- Add **DuckDB HNSW** indexing if corpus exceeds ~20,000 chunks or warm retrieval p95 exceeds 500 ms (once DuckDB removes the experimental persistence flag).
