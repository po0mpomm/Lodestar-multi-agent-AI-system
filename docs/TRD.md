# Lodestar: Technical Requirements

v1.0 · Technical Specification · Companion to the PRD

## Scope

Lodestar is a multi-agent research assistant for the GenAI Intern case study. This document says how we build PRD requirements F1 to F14: one Python process, one DuckDB file, Agno agents and a free model through OpenRouter. Numeric settings are starting values to tune against the evaluation set.

## Design principles

1. **Decide, don’t default.** Retrieval and tools run only when the coordinator or an agent chooses them, and each choice is logged with its reason.
2. **Evidence comes from tool results.** Chunks and tool calls in a response are copied from what ran, never from model text.
3. **Deterministic first, model second.** Rules, parsing and arithmetic are code. The model handles ambiguity and language.
4. **Testable without a model.** Retrieval, tools and routing rules have no LLM dependency.
5. **Measure before tuning.** Chunk size, threshold and rules come from evaluation data, and the README reports the results.

## Case study traceability

Each requirement in the brief maps to a design response and the section that defines it.

| Brief requirement | Design response | Section |
| --- | --- | --- |
| Core agent understands intent and decides between tools and RAG | Rules-first coordinator with an LLM classifier, then agents that choose their own tools | Routing and coordination |
| Load, chunk and embed documents, store in DuckDB | Hash-checked ingestion into one DuckDB file | Ingestion, Data model |
| Retrieve the top relevant chunks | Hybrid vector and keyword search with a relevance threshold | Retrieval |
| Show retrieved context | `chunks` is a required response field, filled from tool results | Response contract |
| At least two tools with structured input and output | Four tools with typed schemas | Tool contracts |
| Two agents plus a coordinator | Retriever agent, General agent and Coordinator, each with its own prompt and tools | Architecture |
| CLI or UI showing answer, agent and chunks | The CLI renders all three from the response object | Interfaces |
| Bonus: classification, skipping RAG, logging, evaluation, performance | Classifier, route table, routing log, evaluation sets, algorithms table | Routing, Routing log, Testing, Algorithms |
| README with diagram, decisions and tradeoffs | Planned outline and a decisions table | README outline, Key design decisions |

The brief also names four pitfalls.

| Pitfall | Prevention |
| --- | --- |
| Always calling RAG | General and maths routes never touch the store, and the evaluation checks for zero retrievals on them |
| Not showing retrieved context | The field is mandatory, and a test asserts it is non-empty on document routes |
| Hardcoded or shallow implementations | Thresholds and sizes come from configuration, tuned on data, with an ablation in the README |
| Fake multi-agent setup | Separate prompts, tools and schemas per agent, a typed hand-off between them, and per-agent entries in the log |

## Architecture

```mermaid
flowchart TD
    CLI["CLI (Typer + Rich)"] --> Coord["Coordinator (RuleRouter -> LLMClassifier)"]
    Coord -->|"document / hybrid"| Ret["RetrieverAgent (search_documents, lookup_document)"]
    Coord -->|"math / general"| Gen["GeneralAgent (calculator, web_search)"]
    Ret -->|"Typed Handoff JSON (hybrid)"| Gen
    Ret --> DB[("DuckDB: FLOAT[384] + FTS BM25")]
```

The Coordinator picks a route, and each specialist uses only its own tools. For two-step queries the Retriever passes a typed hand-off to the General agent. Dependencies point downward: retrieval and tools never import agent code, so they can be tested without a model.

| Component | Responsibility | Uses the LLM |
| --- | --- | --- |
| Coordinator | Classifies the query and picks a route | Only when the rules are unsure |
| Retriever agent | Finds evidence in the documents | Yes |
| General agent | Reasoning, maths and general answers | Yes |
| Tools | Search, lookup, calculate and mock web search | No |
| Retrieval | Hybrid search and context assembly, inside `search_documents` | No |
| Ingestion | Loads, chunks, embeds and stores documents offline | No |
| Routing log | One JSON line per query | No |

## Technology stack

| Concern | Choice |
| --- | --- |
| Language | Python 3.12 |
| Agents | Agno SDK, using its OpenRouter model class |
| Storage and search | DuckDB with the `fts` extension |
| Embeddings | FastEmbed, `BAAI/bge-small-en-v1.5`, 384 dimensions |
| PDF parsing | `pypdf` |
| Schemas and settings | Pydantic and `pydantic-settings` |
| CLI | Typer and Rich |
| Tests and linting | pytest, Ruff, mypy |

Exact versions are pinned in a lockfile.

## Repository layout

```
lodestar/
  src/lodestar/
    config.py          settings from environment
    schemas.py         shared data contracts
    ingestion/         loaders, chunker, pipeline
    retrieval/         embedder, store, hybrid search, context assembly
    tools/             search_documents, lookup_document, calculator, web_search
    agents/            retriever, general
    coordinator/       rules, classifier, coordinator
    routing_log.py     JSONL log writer
    cli.py
  data/                sample documents
  evals/               queries and runner
  tests/
```

## Data model

```sql
CREATE TABLE documents (
  doc_id    VARCHAR PRIMARY KEY,
  path      VARCHAR NOT NULL UNIQUE,
  sha256    VARCHAR NOT NULL,
  title     VARCHAR
);

CREATE TABLE chunks (
  chunk_id    VARCHAR PRIMARY KEY,   -- doc_id:ordinal
  doc_id      VARCHAR NOT NULL,
  ordinal     INTEGER NOT NULL,
  locator     VARCHAR,               -- page or heading
  text        VARCHAR NOT NULL,
  text_sha256 VARCHAR NOT NULL,      -- reuse embeddings for unchanged text
  embedding   FLOAT[384] NOT NULL
);
```

A metadata table records the embedding model, chunk settings and a schema version. If any of them changes, the index is rebuilt from the source files, so there are no migrations.

DuckDB allows one read-write process or several read-only processes on a file, not both. `ingest` opens the file read-write, while `ask` and `chat` open it read-only, so ingesting during a chat session fails with a clear message.

## Ingestion

1. Hash each file and skip it if the hash is unchanged.
2. Extract text, keeping page numbers or headings.
3. Split by heading, paragraph, then sentence, to about 400 tokens with 60 overlap. The embedding model’s 512-token limit must not be exceeded.
4. Embed in batches, reusing stored embeddings for chunks whose text hash is unchanged.
5. Replace that document’s rows in one transaction, and remove rows for deleted files.
6. Rebuild the keyword index once, after all changes.

The keyword index must keep digits. DuckDB’s default `ignore` pattern drops them, which would break searches for years and figures. Use `ignore = '(\\.|[^a-z0-9])+'` and cover it with a test.

## Retrieval

Retrieval lives inside `search_documents`, not in a separate service.

1. Embed the query, with an LRU cache for repeats.
2. Take the top 20 by `array_cosine_similarity` and the top 20 by `match_bm25`.
3. Merge with Reciprocal Rank Fusion: score = sum of 1 / (60 + rank).
4. Drop chunks below the cosine threshold, calibrated on answerable and unanswerable queries.
5. Return the top 5. An empty list means the documents don’t cover the question.

Exact vector search costs O(n·d) for n chunks of d dimensions. Fusion is linear in the number of candidates, using a hash map, and top-k selection uses a heap. We revisit indexing only if measured latency exceeds 500 ms.

## Context assembly and grounding

The response lists the original retrieved chunks. The model receives assembled passages, built in four steps.

1. Sort the retrieved chunks by document and ordinal, and merge consecutive ordinals into one passage. Each passage keeps all its chunk IDs.
2. Add passages in rank order until a 2,000-token budget is reached, and skip any passage that would overflow it.
3. Wrap each passage in a delimited block with its chunk IDs. The prompt says to answer only from these blocks, cite chunk IDs, and state when they don’t answer the question.
4. After generation, remove citations that match no supplied ID. A document answer with no valid citation is marked `ungrounded` in the log.

## Algorithms and complexity

Each structure below removes a model call, a duplicate or a failure mode.

| Component | Structure or algorithm | Cost | Purpose |
| --- | --- | --- | --- |
| Re-ingestion | SHA-256 of each file, then of each chunk’s text, compared with stored hashes | O(n) in chunks | Re-embeds only changed text, even when chunks shift position |
| Chunking | Recursive split over heading, paragraph and sentence separators, with overlap | O(L) in text length | Keeps structure and respects the embedder’s token limit |
| Hybrid merge | Hash map from chunk ID to fused score | O(m), m ≤ 40 | Fuses two ranked lists without sorting either |
| Top-k selection | Bounded heap (`heapq.nlargest`) and SQL top-N | O(m log k) | Returns 5 results without a full sort |
| Query cache | `OrderedDict` as an LRU of 256 entries | O(1) per lookup | Avoids re-embedding repeated queries |
| Context assembly | Sort, interval merge of adjacent chunks, greedy packing | O(k log k) | Removes overlap duplicates and fits the token budget |
| Calculator | Recursive evaluator over allowed `ast` nodes with a depth cap | O(n) in expression size | Safe, bounded arithmetic |
| Router rules | Precompiled regexes and a keyword set | O(q) in query length | Zero-cost routing for clear cases |

## Routing and coordination

| Route | Signal | Path |
| --- | --- | --- |
| `math` | The query is an arithmetic expression or percentage | General agent |
| `document` | Refers to a report, file or known title | Retriever agent |
| `general` | Greeting or clearly open knowledge | General agent |
| `hybrid` | Needs a document value and a calculation | Retriever, then General |

Rules run first and decide only unambiguous cases. Otherwise one classifier call receives the query and document titles, and returns `route`, `confidence` and `reason`. Output is validated with Pydantic and retried once. Invalid or low-confidence results fall back to `hybrid`, favouring correctness over cost.

For hybrid queries the Retriever returns a typed hand-off, and the General agent receives only that object, never the Retriever’s free text. This keeps the two agents genuinely separate. Each agent’s tool loop is capped at 3 iterations.

```python
class Fact(BaseModel):
    chunk_id: str
    source: str
    statement: str
    value: float | None = None
    unit: str | None = None

class Handoff(BaseModel):
    question: str
    facts: list[Fact]
```

### Request lifecycle

| Route | Steps | Model requests |
| --- | --- | --- |
| `math`, rule match | Rule → General agent calls `calculator` → answer | 2 |
| `general`, rule match | Rule → General agent answers without tools | 1 |
| `document` | Rule or classifier → Retriever agent calls `search_documents` → answer from passages | 2 to 3 |
| Any route, rule miss | Adds one classifier request | +1 |
| `hybrid` | Classifier → Retriever extracts typed facts → General agent calculates and answers | 5 |

Counts exclude retries. Free OpenRouter models are rate-limited and the limits change, so check the current figures before running the live evaluation.

## Tool contracts

| Tool | Input | Output | Errors |
| --- | --- | --- | --- |
| `search_documents` | `query`, `top_k` (1 to 10) | Chunks with ID, source, locator, text, scores | Empty index |
| `lookup_document` | `title`, optional `locator` | Matching passage, size-limited | Not found |
| `calculator` | `expression` | Number and normalised expression | Invalid syntax, divide by zero, limit exceeded |
| `web_search` | `query` | Fixture results marked `mock: true` | No match |

The calculator walks a Python syntax tree and allows only numbers and listed operators. It limits expression length, depth and exponent size.

## Response contract

```python
class AssistantResponse(BaseModel):
    answer: str
    route: Literal["math", "document", "general", "hybrid"]
    agents: list[str]
    chunks: list[RetrievedChunk]
    tool_calls: list[ToolCall]
    model: str
    latency_ms: int
```

`chunks` and `tool_calls` are read from the tool-call records, never from model text. Citations that match no retrieved chunk ID are removed.

## Interfaces and configuration

| Command | Purpose |
| --- | --- |
| `lodestar ingest data/` | Build or update the index |
| `lodestar ask "..." --trace` | Answer one query |
| `lodestar chat` | Interactive session |
| `lodestar eval` | Run the evaluation set |

Settings cover `OPENROUTER_API_KEY`, primary and fallback model IDs, database path, chunk sizes, `top_k` and threshold. The repository includes `.env.example`. Agno AgentOS can serve the same two agents for its web UI, but it is optional and adds no required behaviour.

## Reliability and security

- Time out model calls after 30 seconds, retry timeouts, 429 and server errors up to twice with capped backoff, then use the fallback model.
- Fallback models share the free-tier quota, so fallback only helps with model-specific failures.
- Treat retrieved text as untrusted data, delimited from instructions. This reduces prompt injection risk but does not remove it.
- Restrict lookup to indexed documents, with no arbitrary file paths.
- Use parameterised SQL.
- Never log secrets. Free providers may log prompts, so use only non-sensitive documents.

## Routing log

Each query writes one JSON line: request ID, route and reason, agents, tool calls, chunk IDs and scores, model requests, latency and any error.

## Non-functional requirements

| Attribute | Requirement | Verified by |
| --- | --- | --- |
| Retrieval latency | Under 500 ms for up to 10,000 chunks, excluding the model | Benchmark script on generated chunks |
| Repeatability | Temperature 0 for classification and tool calls, pinned lockfile, fixed chunk settings | Two evaluation runs give the same routes |
| Reliability | Timeouts, capped retries and a fallback model, with errors shown as clear messages | Fault-injection tests with a stub model |
| Privacy | Only non-sensitive documents are sent to free providers | Stated in README and CLI first-run notice |
| Portability | Python 3.12 on macOS, Linux and Windows, no GPU, first run downloads the embedding model | Setup tested from a clean clone |
| Maintainability | Strict typing, linting and a coverage gate on retrieval, tools and routing | CI |

## Testing and evaluation

- Unit tests: chunker, rank fusion, calculator, rules and re-ingestion.
- Integration tests: ingestion to retrieval on sample files, and the coordinator with a stub model.
- Evaluation: the 10 PRD queries, scoring route, retrieval hit at 5, correct refusal, numeric result, request count and latency.
- Live model runs are manual, to protect the free-tier limits.

### Evaluation design

Two datasets keep tuning cheap and final results honest.

- **Retrieval set:** about 20 questions written from the sample documents, each with its gold chunk or section, plus 8 questions the documents can’t answer. It runs locally with no model, and it tunes chunk size, fusion and the relevance threshold.
- **End-to-end set:** the 10 PRD queries, run against a live model only for final results.

| Metric | Definition |
| --- | --- |
| Route accuracy | Share of queries routed as labelled |
| Hit@5 | Share of answerable queries with the gold chunk in the top 5 |
| MRR | Mean of 1 / rank of the gold chunk |
| Refusal accuracy | Share of unanswerable queries that return no evidence |
| Numeric exactness | Share of calculations matching the expected value |
| Requests and latency | Model requests per query, and p50 and p95 time |

The README reports an ablation: vector only, keyword only, hybrid without the threshold, and hybrid with it. The threshold is chosen by sweeping it over the retrieval set and taking the value with the best F1 between answerable and unanswerable queries.

### Quality gates

- GitHub Actions runs Ruff, `mypy --strict` and pytest on every push, with model calls stubbed.
- A coverage gate applies to retrieval, tools and routing, the modules that need no model.
- A Makefile provides `setup`, `ingest`, `ask`, `eval` and `test`.
- The repository includes a lockfile, `.env.example` and sample documents, so a clean clone runs in three commands.

## Key design decisions

| Decision | Chosen | Rejected | Reason | Revisit when |
| --- | --- | --- | --- | --- |
| Orchestration | Own coordinator feeding Agno agents | Agno Team route mode | Route mode spends a leader model call on every query. A coordinator lets rules decide cheap cases and plan two-step queries | The pinned Agno version supports rule-based routing |
| Vector search | Exact scan | HNSW index | DuckDB marks persisted HNSW indexes as experimental, and exact search is fast at this size | Above about 100,000 chunks or retrieval over 500 ms |
| Keyword search | DuckDB BM25 | In-memory BM25 library | One store and one transaction, with no second index to keep consistent | Never expected |
| Score merging | Reciprocal Rank Fusion | Weighted score sum | Cosine and BM25 scores are on different scales, but ranks are comparable | A labelled set shows tuned weights win |
| Irrelevance | Cosine threshold | Rank only | Fused ranks always return something, so they can’t signal that nothing matches | A reranker is added |
| Embeddings | Local FastEmbed | OpenRouter embeddings | The free quota is kept for generation, and ingestion works offline | Retrieval quality is the bottleneck |
| Interface | CLI first, AgentOS later | UI first | The brief makes UI optional, and a CLI shows every required field | All P0 and P1 items are done |

## Delivery order

| Stage | Builds | Requirements |
| --- | --- | --- |
| 1 | Schema, ingestion, retrieval | F1 to F4, F13 |
| 2 | Tools and tests | F6, F8 |
| 3 | Agents and coordinator | F5, F7, F9 |
| 4 | CLI and routing log | F10, F11 |
| 5 | Evaluation and README | F12 |
| 6 | AgentOS, if time permits | F14 |

## README outline

The README is where the “thinking” criterion is scored, so it follows the order a reviewer reads in.

1. The problem, and the headline evaluation results.
2. Architecture diagram, drawn in Mermaid.
3. One worked example per route, showing the answer, agent and chunks.
4. Design decisions, taken from the decisions table.
5. Tradeoffs and known limits.
6. Evaluation method, results and the ablation table.
7. Setup and run commands.
8. A short tour of the repository.

## Limitations and future work

- Past about 100,000 chunks, move to an approximate index or a server database.
- A cross-encoder reranker would improve precision at the cost of latency.
- Each query is independent, so there is no conversation memory or query rewriting.
- Scanned PDFs and tables need OCR and layout-aware parsing.
- Delimiting retrieved text reduces prompt-injection risk but does not remove it.
- Free-model quality and availability vary between runs.

## To verify early

- Tool calling and structured output work reliably on both chosen models.
- The pinned Agno version exposes tool results as needed for the response contract.
- DuckDB `fts` installs on the target machine, since first use downloads the extension.
