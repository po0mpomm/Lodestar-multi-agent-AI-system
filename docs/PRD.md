# Lodestar: Product Requirements

v1.0 · Product Specification · GenAI Intern Case Study

## Summary

Lodestar is a multi-agent research assistant. It answers general questions, answers from a document knowledge base and uses tools when needed. A coordinator picks the path for each query, and every response shows the answer, the agent that handled it and any retrieved chunks.

## Problem

A single chatbot that always searches documents wastes calls, adds noise and hides where its answers came from. Users need answers they can check, from a system that retrieves or calculates only when the question calls for it.

## What the brief asks for

| The brief requires | Covered by |
| --- | --- |
| Core agent that understands intent and decides between tools and RAG | F5, F7, F8 |
| RAG over PDF, text or markdown, stored in DuckDB, with top chunks retrieved | F1 to F3 |
| Retrieved context shown in the output | F4 |
| At least two tools with structured inputs and outputs | F6 |
| Two agents plus a coordinator, with real separation | F5, F9 |
| CLI or UI showing answer, agent and chunks | F10, F14 |
| GitHub repository and README with diagram, decisions and tradeoffs | Deliverables |
| Bonus: classification, skipping RAG, logging, evaluation set, performance | F7, F8, F11, F12, F13 |

The brief recommends Agno and a free OpenRouter model. Lodestar uses the Agno SDK for its agents, with AgentOS kept optional.

## Goals and non-goals

**Goals**

- Route each query correctly to retrieval, reasoning and tools, or both in sequence.
- Ground document answers in visible, cited chunks, and say so when the documents don’t cover a question.
- Keep the code modular, tested and explainable.
- Run on free models within their request limits.

**Non-goals for v1**

- User accounts, permissions or multi-tenancy.
- A custom web front end.
- Live web search (the tool is mocked behind a replaceable interface).
- Scanned PDFs, images or very large document sets.

## Users and key scenarios

| User | Need | Example query |
| --- | --- | --- |
| Researcher | Facts from documents, with proof | “What does the report say about retention?” |
| General user | Direct answers and maths | “What is 18% of 2,450?” |
| Analyst | Combine both | “Take the revenue in the report and project 12% growth.” |
| Reviewer | See how the system decided | Any query, with the trace on |

## Functional requirements

P0 is required by the brief. P1 is bonus or recommended work that we plan to include. P2 is optional.

| ID | Requirement | Priority | Done when |
| --- | --- | --- | --- |
| F1 | Ingest PDF, text and markdown | P0 | One command loads a folder |
| F2 | Chunk, embed and store in DuckDB | P0 | Chunks keep source and page or heading |
| F3 | Retrieve the top relevant chunks | P0 | Results are ranked and scored |
| F4 | Show retrieved context | P0 | Chunk text and source appear with the answer |
| F5 | Coordinator and two specialist agents | P0 | Each agent has its own instructions and tools |
| F6 | At least two tools with typed inputs and outputs | P0 | Calculator, document lookup and mock web search work |
| F7 | Classify queries before routing | P1 | Each query gets a route and a reason |
| F8 | Skip retrieval for general and maths queries | P1 | Those queries trigger no search |
| F9 | Handle two-step queries with a typed hand-off | P1 | Retrieved values reach the calculator through a typed object |
| F10 | Command-line interface | P1 | Shows answer, agent and chunks |
| F11 | Routing log | P1 | Each run records route, tool calls and latency |
| F12 | Evaluation set of 10 queries | P1 | One command prints the scores |
| F13 | Skip unchanged files on re-ingestion | P2 | A second run embeds nothing new |
| F14 | Agno AgentOS interface | P2 | Agents are usable from its UI |

## System overview

```
CLI (AgentOS optional)
        |
Coordinator: rules first, LLM classifier if unsure
        |
        |-- Retriever agent: search_documents, lookup_document
        |-- General agent:   calculator, web_search (mock)
        |-- Both:            Retriever, then General, via a typed hand-off
        |
DuckDB: chunks, vectors, keyword index
```

The full architecture diagram is in the technical requirements.

| Component | Responsibility | Choice |
| --- | --- | --- |
| Coordinator | Classify and route | Python rules with an LLM classifier |
| Agents | Reason and call tools | Agno SDK |
| Model | Generation | `google/gemma-4-31b-it:free` via OpenRouter, with `nvidia/nemotron-3-ultra-550b-a55b:free` as fallback |
| Embeddings | Vectorise text | A small local model |
| Store | Chunks, vectors, keyword index | DuckDB |
| Retrieval | Find evidence | Vector and BM25 search, merged by rank fusion |

## Behaviour rules

- Document answers use only retrieved evidence and cite it.
- If no chunk passes the relevance threshold, the assistant says the documents don’t cover the question.
- Text inside documents is treated as data, never as instructions.
- The calculator accepts only an allowed set of operations and never uses `eval`.
- Mock search results are labelled as mock.

## Quality requirements and success metrics

These are proposed targets, to be checked against measured results.

| Measure | Target |
| --- | --- |
| Routing accuracy on the evaluation set | At least 9 of 10 |
| Correct chunk in the top 5, for document queries | At least 90% |
| Unneeded retrieval on general or maths queries | None |
| Local retrieval time | Under 500 ms |
| Model requests per query | 3 or fewer for typical queries |
| Failures | Clear message, with limited retries and model fallback |
| Secrets | API key read from the environment, never committed |

The 10 queries cover 4 document questions, 2 maths, 2 general, 1 two-step and 1 that the documents can’t answer.

## Key tradeoffs

| Decision | Gain | Cost |
| --- | --- | --- |
| Rules-first routing | Fewer model calls, predictable paths | Rules need testing and can miss unusual phrasing |
| Hybrid retrieval | Matches both meaning and exact terms | More logic than vector search alone |
| Local embeddings | No embedding API limits | Larger install and first-run download |
| Free models | No token cost | Rate limits and changing availability |

## Milestones

1. Ingestion and retrieval: documents return ranked chunks.
2. Tools: all four pass unit tests.
3. Agents and coordinator: all key scenarios run.
4. Interface and routing log: answers show agent and evidence.
5. Evaluation: scores recorded and weak cases fixed.
6. Submission: README and repository are ready.

## Risks

| Risk | Mitigation |
| --- | --- |
| Free-tier request limits run out | Test with stubbed model calls and run the live evaluation sparingly |
| A free model is withdrawn or calls tools badly | Keep model IDs in configuration and test the fallback |
| Poor PDF text extraction | Check extracted text on the sample documents early |
| Over-engineering | Finish all P0 items before any P1 work |

## Deliverables

- GitHub repository with setup steps, sample documents and tests.
- README with architecture diagram, design decisions and tradeoffs.
- Evaluation set and measured results.

## Scope decisions

- **Sample knowledge base:** 7 synthetic documents (`.pdf`, `.md`, `.txt`) covering financial reporting, remote work policy, product FAQ, security runbook, onboarding, engineering handbook, and architecture notes. Any new folder of documents can be indexed via `lodestar ingest <dir>`.
- **Interface:** Typer + Rich CLI renders the answer, handling agent(s), route rationale, retrieved chunks, and `--trace` tool calls; an Agno AgentOS entrypoint remains a clean optional extension over `open_coordinator()`.
