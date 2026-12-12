# Retrieval Engine Architecture Note

## Storage Layout

Lodestar stores document metadata, text chunks, and 384-dimensional float embeddings inside a single DuckDB database file. Keyword indexing uses the built-in FTS extension with a digit-preserving token pattern so financial years and metrics remain searchable.

## Latency Budget

Local hybrid retrieval (top-20 cosine similarity plus top-20 BM25 merged via Reciprocal Rank Fusion with k=60) is budgeted at under 500 ms for up to 10,000 chunks on CPU hardware. Context assembly packs merged passages into a 2,000-token window before generation.
