<div align="center">

# Lodestar

**Multi-Agent AI Research Assistant · Agno AgentOS · Hybrid DuckDB RAG · Typed Tools**

[![CI](https://github.com/po0mpomm/Lodestar-multi-agent-AI-system/actions/workflows/ci.yml/badge.svg)](https://github.com/po0mpomm/Lodestar-multi-agent-AI-system/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab?logo=python&logoColor=white)
![Agno 3.3+](https://img.shields.io/badge/agno-3.3%2B%20AgentOS-0ea5e9)
![DuckDB](https://img.shields.io/badge/duckdb-vector%20%2B%20BM25-eab308?logo=duckdb&logoColor=black)
![Typing mypy strict](https://img.shields.io/badge/mypy-strict-10b981)
![Tests 131 passed](https://img.shields.io/badge/tests-131%20passed%20%7C%2093.6%25%20cov-22c55e)

<p>
  <a href="#1-headline-evaluation-results">Benchmarks</a> ·
  <a href="#2-architecture">Architecture</a> ·
  <a href="#3-worked-live-examples">Live Examples</a> ·
  <a href="#4-design-decisions">Design Decisions</a> ·
  <a href="#5-tradeoffs-privacy--known-limits">Tradeoffs</a> ·
  <a href="#6-evaluation-method--ablation">Ablation</a> ·
  <a href="#7-quickstart">Quickstart</a> ·
  <a href="#8-repository-tour">Repo Tour</a>
</p>

</div>

---

Lodestar routes every query to the right specialist path—**general reasoning**, **safe AST arithmetic**, **hybrid DuckDB document retrieval**, or a **two-step typed hand-off**—skipping unnecessary RAG calls and surfacing the handling agent(s), routing rationale, retrieved chunks, and tool trace in both the **Rich CLI** and the **Agno AgentOS Web UI** (`lodestar serve`).

| Capability | Implementation |
|---|---|
| **Intent Classification** | Linear-time `RuleRouter` ($O(q)$ regex + indexed title tokens) → Pydantic `LLMClassifier` only on ambiguity |
| **True Multi-Agent Isolation** | `RetrieverAgent` (`search_documents`, `lookup_document`) and `GeneralAgent` (`calculator`, `web_search`) share zero tools; `hybrid` passes only verified Pydantic `Handoff` JSON |
| **Hybrid DuckDB RAG** | Single `.duckdb` file combining `FLOAT[384]` exact cosine (`FastEmbed` `bge-small-en-v1.5`) + digit-preserving `fts` BM25 fused via RRF ($k=60$) and a calibrated `0.70` threshold |
| **Dual Interfaces** | Typer + Rich CLI (`ingest`, `ask`, `chat`, `serve`, `doctor`, `eval`) + **Agno AgentOS** (`/ui`, `/docs`, `/agents`, `/workflows`, compatible with `os.agno.com`) |

> [!TIP]
> Launch the interactive local Research Workbench UI with `lodestar serve` and open `http://127.0.0.1:7777/ui` (or connect `https://os.agno.com` to `http://127.0.0.1:7777`) to inspect live agent routing, clickable `[chunk_id]` citations, cosine similarity bars, and tool-call traces.

---

## 1. Headline Evaluation Results

### Live End-to-End Evaluation (`lodestar eval --live`, 10 Queries)

Measured live against OpenRouter (`google/gemma-4-31b-it:free` primary with automatic failover + persisted 5-min circuit breaker to `nvidia/nemotron-3-ultra-550b-a55b:free`), covering 4 document, 2 math, 2 general (including mock web search), 1 hybrid two-step, and 1 unanswerable refusal query:

| Metric | Target | Measured Live | Status |
|---|---|---|---|
| **Routing accuracy (10 queries)** | >= 9 / 10 | **10 / 10 (100%)** | Pass |
| **Unneeded RAG on math / general** | 0 | **0** | Pass |
| **Hit@5 (document & hybrid)** | >= 90% | **100%** | Pass |
| **MRR (live E2E)** | — | **1.000** | Pass |
| **Refusal accuracy (unanswerable)** | — | **100% (1 / 1)** | Pass |
| **Numeric exactness** | — | **100% (3 / 3)** | Pass |
| **Fact substring accuracy** | — | **100%** | Pass |
| **Avg model requests / query** | <= 3 typical | **3.1** *(includes upstream 429 failovers)* | Pass |
| **End-to-end latency (live LLM)** | — | **p50: 7.87 s · p95: 15.05 s** *(max 18.92 s)* | Measured |

> [!NOTE]
> 9 of the 10 E2E queries match `RuleRouter` directly (0 classifier calls) and 1 exercised `LLMClassifier`. Running `lodestar eval --live` writes the full per-query JSON report locally to `evals/results/e2e_live.json`.

### Local Retrieval & Performance Benchmarks (0 LLM Calls)

| Metric | Target | Measured |
|---|---|---|
| **Hit@5 (30-query retrieval set, 7 docs / 27 chunks)** | >= 90% | **100%** at `0.70` *(95.5% at `0.71` max-F1)* |
| **MRR (hybrid + threshold `0.70`)** | — | **1.000** *(0.955 at `0.71`)* |
| **Refusal accuracy (8 unanswerable queries)** | — | **87.5% (7 / 8)** at `0.70` · **100% (8 / 8)** at `0.71` (F1 `0.9767`) |
| **10,000-chunk warm retrieval (~280-word chunks, `FastEmbedder`)** | < 500 ms | **p50: 279.8 ms · p95: 289.6 ms** |
| **Cold single-shot `lodestar ask` first search** | — | **~935 ms** *(~500 ms ONNX load + ~427 ms DuckDB `LOAD fts`)* |
| **Automated verification suite** | >= 80% core | **131 passed · 93.57% total coverage · 0 mypy/Ruff/layer issues** |

---

## 2. Architecture

```mermaid
flowchart TD
    classDef ui fill:#0f172a,stroke:#38bdf8,color:#f8fafc,stroke-width:2px
    classDef coord fill:#1e1b4b,stroke:#818cf8,color:#f8fafc,stroke-width:2px
    classDef ret fill:#064e3b,stroke:#34d399,color:#f8fafc,stroke-width:2px
    classDef gen fill:#3b0764,stroke:#c084fc,color:#f8fafc,stroke-width:2px
    classDef tool fill:#1e293b,stroke:#94a3b8,color:#f1f5f9
    classDef db fill:#422006,stroke:#fbbf24,color:#fef3c7,stroke-width:2px

    CLI["CLI (Typer + Rich)"]:::ui --> Coord["Coordinator"]:::coord
    UI["Agno AgentOS & Local /ui (lodestar serve)"]:::ui --> Coord

    Coord -->|"O(q) regex + title frozenset"| Rules{"RuleRouter"}:::coord
    Rules -->|"Unambiguous (0 LLM calls)"| Dispatch["Route Dispatch"]:::coord
    Rules -->|"Ambiguous (None)"| Clf["LLM Classifier (1 call, Pydantic)"]:::coord
    Clf --> Dispatch

    Dispatch -->|"math / general"| Gen["General Agent (Agno)"]:::gen
    Dispatch -->|"document"| Ret["Retriever Agent (Agno)"]:::ret
    Dispatch -->|"hybrid (2-step)"| Ret
    Ret -->|"Typed Handoff JSON only"| Gen

    Gen --> Calc["calculator (AST Decimal)"]:::tool
    Gen --> Web["web_search (mock fixture)"]:::tool
    Ret --> Search["search_documents (Hybrid RRF)"]:::tool
    Ret --> Lookup["lookup_document (indexed only)"]:::tool

    Search --> Store[("DuckDB: FLOAT[384] + FTS BM25")]:::db
    Lookup --> Store
    Coord --> Log["Rotating JSONL Routing Log"]:::tool
```

**How real multi-agent separation is enforced:**
- **Tool isolation:** `RetrieverAgent` only receives `[search_documents, lookup_document]`; `GeneralAgent` only receives `[calculator, web_search]`.
- **Typed hand-off boundary:** On `hybrid` queries, `GeneralAgent` receives only a verified Pydantic `Handoff` JSON—never free-text prose from `RetrieverAgent`.
- **Ledger-backed evidence:** Every `chunks` and `tool_calls` entry in `AssistantResponse` comes from a per-request `ContextVar` `RequestLedger`, never parsed from LLM text.
- **Static architecture enforcement:** `import-linter` verifies strict downward layer boundaries (`cli -> server -> evaluation -> coordinator -> agents -> tools -> ingestion -> retrieval -> schemas -> config`) on every CI push.

<details>
<summary><strong>Inspect Two-Step Hybrid Sequence Diagram (Retriever → Typed Handoff → General)</strong></summary>

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Coord as Coordinator
    participant Ledger as RequestLedger (ContextVar)
    participant Ret as RetrieverAgent
    participant DB as DuckDB (Cosine + BM25)
    participant Gen as GeneralAgent
    participant Calc as AST Calculator

    User->>Coord: "Take FY2025 revenue in the report and project 12% growth."
    Coord->>Coord: RuleRouter -> Route.HYBRID (0 LLM calls)
    Coord->>Ret: extract_handoff(query)
    Ret->>DB: search_documents("FY2025 annual revenue")
    DB-->>Ledger: Record verified chunks + scores
    DB-->>Ret: Delimited <document_evidence> blocks only
    Ret-->>Coord: Handoff(facts=[{chunk_id: "62a0968481db:0", value: 48.0}])
    Coord->>Gen: answer_from_handoff(Handoff JSON only)
    Gen->>Calc: calculator("48.0 * 1.12")
    Calc-->>Ledger: Record ToolCall(ok=True, 0 ms)
    Calc-->>Gen: {"value": 53.76}
    Gen-->>Coord: "Projected revenue is 53.76 million USD [62a0968481db:0]."
    Coord->>Coord: Verify [chunk_id] citations against RequestLedger
    Coord-->>User: AssistantResponse(answer, agents=["retriever","general"], chunks, tool_calls)
```

</details>

---

## 3. Worked Live Examples

Real captured live OpenRouter outputs—click any route below to inspect the answer, handling agent(s), retrieved chunks, and `--trace` tool calls:

<details open>
<summary><strong>Route 4 · <code>hybrid</code> — Two-Step Typed Handoff (Retriever → General + <code>calculator</code>)</strong></summary>

```text
$ lodestar ask "Take the FY2025 annual revenue in the report and project 12% growth." --trace

Answer (grounded):
  Based on the FY2025 annual revenue of 48.0 million USD [62a0968481db:0], a projected 12% growth
  would result in 53.76 million USD.

Routing & Execution:
  Agents: retriever, general | Route: hybrid (rule: document reference + calculation signal)

Retrieved Chunks (3):
  62a0968481db:0 | q4_annual_report_2025.pdf | page 1 | cosine 0.780
  62a0968481db:1 | q4_annual_report_2025.pdf | page 2
  62a0968481db:2 | q4_annual_report_2025.pdf | page 3

Tool Calls Trace:
  1. search_documents({'query': 'FY2025 annual revenue', 'top_k': 10}) -> ok (960 ms)
  2. calculator({'expression': '48.0 * 1.12'}) -> ok (0 ms)
```

</details>

<details>
<summary><strong>Route 3 · <code>document</code> — Hybrid DuckDB RAG + Verified <code>[chunk_id]</code> Citations</strong></summary>

```text
$ lodestar ask "What does the report say about FY2025 revenue?" --trace

Answer (grounded):
  Total Annual Revenue: $48.0 million USD — a 20% increase from $40.0 million in FY2024 [62a0968481db:0].
  Recurring software subscriptions accounted for 82% of total revenue ($39.36 million) [62a0968481db:0].
  Q1–Q4 2025: $10.5M, $11.4M, $12.6M, $13.5M [62a0968481db:1].
  FY2026 outlook: 15–18% growth, targeting $55.2–56.6 million [62a0968481db:2].

Routing & Execution:
  Agents: retriever | Route: document (rule: explicit document or title reference)

Retrieved Chunks (3):
  62a0968481db:0 | q4_annual_report_2025.pdf | page 1 | cosine 0.792 | RRF 0.0328
  62a0968481db:1 | q4_annual_report_2025.pdf | page 2 | cosine 0.733 | RRF 0.0320
  62a0968481db:2 | q4_annual_report_2025.pdf | page 3 | cosine 0.768 | RRF 0.0318

Tool Calls Trace:
  search_documents({'query': 'FY2025 revenue', 'top_k': 10}) -> ok (935 ms)
```

</details>

<details>
<summary><strong>Route 1 · <code>math</code> — Safe AST Arithmetic (0 RAG Calls)</strong></summary>

```text
$ lodestar ask "What is 18% of 2,450?" --trace

Answer (grounded): 18% of 2,450 is **441**.
Routing & Execution: Agents: general | Route: math (rule: pure arithmetic or percentage expression)
Retrieved Chunks: none (retrieval skipped or no match).
Tool Calls Trace: calculator({'expression': '18% of 2450'}) -> ok (0 ms)
```

</details>

<details>
<summary><strong>Route 2 · <code>general</code> — Direct Reasoning & Mock Web Search (0 RAG Calls)</strong></summary>

```text
$ lodestar ask "Hello! Who are you?" --trace

Answer (grounded): I'm the General Agent for Lodestar. How can I help you today?
Routing & Execution: Agents: general | Route: general (rule: greeting/conversational)
Retrieved Chunks: none (retrieval skipped or no match).
Tool Calls Trace: No tools called
```

</details>

---

## 4. Design Decisions

| Decision | Chosen | Rejected | Why | Revisit When |
|---|---|---|---|---|
| **Orchestration** | Python `Coordinator` + Agno `Agent`s | LangGraph / Agno `Team(route)` | Avoids mixing two orchestration stacks and saves 1 leader LLM call per query via `RuleRouter`. | Routes gain cycles, retry loops, or HITL pauses. |
| **Vector + Keyword Store** | Single DuckDB file (`FLOAT[384]` + `fts` BM25) | Qdrant / Milvus + separate BM25 | One file, one transaction, exact recall, 279.8 ms p50 at 10k realistic chunks (warm session). | Corpus > ~20,000 chunks or warm p95 > 500 ms. |
| **Score Merging** | Reciprocal Rank Fusion ($k=60$) | Weighted score sum | Cosine and BM25 sit on incomparable scales; RRF merges ranks in $O(m)$. | Labelled tuning shows learned weights win. |
| **Irrelevance Detection** | Union cosine threshold (`0.70`) | Rank-only top-k | Rank-only always returns chunks; thresholding lets Lodestar refuse unanswerable queries. | Adding a cross-encoder reranker. |
| **Embeddings** | Local FastEmbed (`BAAI/bge-small-en-v1.5`) | OpenRouter embeddings | Preserves free API quota for generation and enables offline ingestion. | Domain jargon requires larger embeddings. |
| **Resilience** | `TokenBucket` + atomic `DailyBudget` + `RunStatus.error` failover + 5-min persisted cooldown | Raw single-model call | Free-tier providers intermittently return 429; quiet failover + persisted cooldown keeps requests fast. | Moving to paid SLA endpoints. |
| **Interface** | Typer + Rich CLI + Agno AgentOS (`lodestar serve`, `/ui`, `/docs`) | Heavy React / Node frontend | CLI is fast and snapshot-testable; AgentOS exposes isolated agents, the Coordinator workflow (`os.agno.com`), and a zero-build XSS-safe `/ui` page over one warm runtime. | Multi-user auth / multi-tenant SaaS deployment. |

Read the complete rationale, complexity table, and failure-mode analysis in [docs/architecture_decisions.md](docs/architecture_decisions.md) (**ADR-001 to ADR-009**).

---

## 5. Tradeoffs, Privacy & Known Limits

> [!IMPORTANT]
> **Privacy Notice:** Free-tier OpenRouter providers may log prompts and retrieved excerpts. **Only index and query non-sensitive documents** when running against free endpoints. The same notice is displayed in both the CLI and `/ui`.

- **OpenRouter free-tier rate limits** (20 RPM / 50 RPD without \$10 credit): mitigated with `RuleRouter`, `TokenBucket` (15 RPM), `FileLock`-protected `DailyBudget` (counts only completed calls, never failed 429s), quiet failover + merged persisted 5-minute cooldown, and stubbed CI tests.
- **Cold-start vs. warm retrieval:** Single-shot `lodestar ask` pays ~935 ms on its first document search (~500 ms ONNX load + ~427 ms DuckDB `LOAD fts`). Warm sessions (`lodestar chat`, `lodestar serve`, `eval`) run in **< 15 ms** on 27 chunks and **279.8 ms p50 / 289.6 ms p95** on 10,000 realistic ~280-word chunks with real `FastEmbedder` (FTS rebuild takes ~7.3 s at 10k chunks).
- **Linear scan ceiling & threshold margin:** Exact cosine + BM25 scales linearly and approaches 500 ms around ~18k–20k realistic chunks. `BAAI/bge-small-en-v1.5` also clusters in-domain queries tightly around `[0.68, 0.74]`, so the global threshold (`0.70` default; `0.71` max-F1) has a narrow window until a cross-encoder reranker is added.
- **Document parsing scope:** Supports text-selectable `.pdf` (`pypdf`), `.md`, and `.txt`. Scanned/image-only PDFs (or vector-flattened print-to-PDF files with zero text operators) log a clear warning and are skipped without creating ghost index rows; layout-aware parsing / OCR is a clean future drop-in behind `lodestar/ingestion/loaders.py`.
- **Stateless turns:** Each `ask`, `chat`, or `/api/ask` request is independent (no cross-turn conversation memory).
- **Prompt-injection defense-in-depth:** `search_documents` and `lookup_document` return only `<document_evidence>`-delimited, XML-escaped, tag-neutralised blocks to the LLM; `grounded=True` requires an executed doc tool + verified citation or explicit refusal; hybrid `Handoff` IDs are checked against `RequestLedger`; invalid citations are stripped post-generation—reducing risk without claiming complete immunity.

---

## 6. Evaluation Method & Ablation

Two separate datasets keep offline tuning free while measuring real end-to-end quality live:

1. **`evals/retrieval_set.jsonl`** (22 answerable + 8 unanswerable queries across 7 docs / 27 chunks): sweeps `cosine_threshold` (`0.25`–`0.83`) locally with `FastEmbedder` (`python evals/tune.py`).
2. **`evals/e2e_set.jsonl`** (10 PRD queries): runs offline via `lodestar eval` (CI stub) or live via `lodestar eval --live` (OpenRouter).

<details open>
<summary><strong>Retrieval Ablation Table (Offline 30-Query Benchmark, Real <code>FastEmbedder</code>)</strong></summary>

| Retrieval Mode | Hit@5 | MRR | Refusal Accuracy |
|---|---:|---:|---:|
| Vector only | 1.000 | 0.955 | 0.000 |
| BM25 only | 1.000 | 0.977 | 0.000 |
| Hybrid RRF (no threshold) | 1.000 | 0.977 | 0.000 |
| Hybrid RRF + threshold (`0.70`, default) | **1.000** | **1.000** | 0.875 |
| **Hybrid RRF + threshold (`0.71`, max-F1 `0.9767`)** | 0.955 | 0.955 | **1.000** |

</details>

---

## 7. Quickstart

<details open>
<summary><strong>Windows (PowerShell)</strong></summary>

```powershell
# 1. Create Python 3.12 virtual environment and install pinned dependencies
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install -e ".[dev]"

# 2. Configure OpenRouter API key (use non-sensitive documents only)
copy .env.example .env
# Edit .env and set OPENROUTER_API_KEY=...

# 3. Ingest documents and verify setup
.venv\Scripts\lodestar ingest data/
.venv\Scripts\lodestar doctor

# 4. Option A — Run via Rich CLI
.venv\Scripts\lodestar ask "What is 18% of 2,450?" --trace
.venv\Scripts\lodestar ask "What does the report say about FY2025 revenue?" --trace
.venv\Scripts\lodestar ask "Take the FY2025 annual revenue in the report and project 12% growth." --trace

# 4. Option B — Launch Agno AgentOS + Local Research Workbench UI
.venv\Scripts\lodestar serve
# Local UI:       http://127.0.0.1:7777/ui
# OpenAPI Docs:   http://127.0.0.1:7777/docs
# Agno Control:   connect https://os.agno.com to http://127.0.0.1:7777
```

</details>

<details>
<summary><strong>macOS / Linux</strong></summary>

```bash
# 1. Create Python 3.12 virtual environment and install pinned dependencies
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e ".[dev]"

# 2. Configure OpenRouter API key (use non-sensitive documents only)
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY=...

# 3. Ingest documents and verify setup
.venv/bin/lodestar ingest data/
.venv/bin/lodestar doctor

# 4. Option A — Run via Rich CLI
.venv/bin/lodestar ask "What is 18% of 2,450?" --trace
.venv/bin/lodestar ask "What does the report say about FY2025 revenue?" --trace
.venv/bin/lodestar ask "Take the FY2025 annual revenue in the report and project 12% growth." --trace

# 4. Option B — Launch Agno AgentOS + Local Research Workbench UI
.venv/bin/lodestar serve
# Local UI:       http://127.0.0.1:7777/ui
# OpenAPI Docs:   http://127.0.0.1:7777/docs
# Agno Control:   connect https://os.agno.com to http://127.0.0.1:7777
```

</details>

<details>
<summary><strong>Full CLI & Quality Gate Command Reference</strong></summary>

| Command | Purpose |
|---|---|
| `lodestar ingest <dir>` | Hash-checked incremental ingestion of `.pdf`, `.md`, `.txt` into DuckDB + FTS rebuild |
| `lodestar ask "<query>" --trace` | Single-shot query showing answer, agent(s), route rationale, chunks, and tool trace |
| `lodestar chat --trace` | Warm interactive CLI REPL (`/trace` to toggle, `/exit` to quit) |
| `lodestar serve [--host] [--port]` | Start Agno AgentOS (`127.0.0.1:7777`) exposing `/ui`, `/docs`, `/agents`, `/workflows` |
| `lodestar doctor` | Verify `.env`, daily budget, model cooldowns, DuckDB chunk count, and FTS timestamp |
| `lodestar eval [--live]` | Run the 10-query evaluation suite (offline deterministic stub by default, or live OpenRouter) |
| `make lint` / `make test` | Run Ruff format+lint, `mypy --strict`, `import-linter`, and pytest with coverage gate |

</details>

---

## 8. Repository Tour

```text
lodestar/
├── src/lodestar/
│   ├── config.py           Typed Pydantic settings (env + .env)
│   ├── schemas.py          Frozen contracts (Route, Handoff, AssistantResponse)
│   ├── errors.py           Domain error hierarchy
│   ├── ledger.py           ContextVar per-request evidence & tool-call ledger
│   ├── routing_log.py      Thread-safe, secret-redacting, rotating JSONL log
│   ├── ingestion/          Loaders (.pdf/.md/.txt), O(L) chunker, SHA-256 pipeline
│   ├── retrieval/          FastEmbedder, DuckDB store, RRF fusion, LRU cache, KMP context merge
│   ├── tools/              AST calculator, document search/lookup, cached mock web search, registry
│   ├── agents/             Prompts, AgnoRunner (circuit breaker + failover), Retriever & General agents
│   ├── coordinator/        RuleRouter, LLMClassifier, Coordinator, shared runtime factory
│   ├── evaluation.py       Labelled end-to-end evaluation (stub or live)
│   ├── testing.py          Deterministic stub runner for offline tests
│   ├── server.py           Agno AgentOS server, Coordinator workflow, typed /api/ask, and /ui
│   ├── static/ui.html      Zero-build, XSS-safe local Research Workbench UI (CSP-hardened)
│   └── cli.py              Typer + Rich CLI (ingest, ask, chat, serve, doctor, eval)
├── data/                   7 sample documents (.pdf/.md/.txt) + mock_web.json
├── evals/                  retrieval_set.jsonl, tune.py, e2e_set.jsonl, run_eval.py
├── bench/                  10,000-chunk retrieval latency benchmark
├── tests/
│   ├── unit/               Unit & Hypothesis property tests (chunker, loaders, embedder, fusion, context, tools, routing, log)
│   ├── integration/        End-to-end DuckDB ingestion, retrieval, Coordinator, AgentOS server, and CLI tests
│   └── fault/              Budget, retry, failover, circuit-breaker, and DB-lock resilience tests
└── docs/                   PRD, TRD, and Architecture Decision Records (ADR-001 to ADR-009)
```

---

## 9. What I Would Do Next

- Add a lightweight **cross-encoder reranker** behind a config flag if corpus size grows past ~10k chunks or cosine score separation narrows.
- Add **DuckDB HNSW** indexing if corpus exceeds ~20,000 chunks or warm retrieval p95 exceeds 500 ms (once DuckDB removes the experimental persistence flag).
- Add an optional `[ocr]` fallback (`pypdfium2` + `rapidocr-onnxruntime`) in `loaders.py` for scanned or print-flattened PDFs.
