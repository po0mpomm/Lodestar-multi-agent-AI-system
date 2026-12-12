"""Embedding abstraction, FastEmbed implementation, and deterministic test fake."""

from __future__ import annotations

import hashlib
import math
import threading
from typing import Any, Protocol

from fastembed import TextEmbedding

from lodestar.errors import ConfigError


class Embedder(Protocol):
    """Seam for text embedding and token counting."""

    @property
    def dim(self) -> int: ...

    def count_tokens(self, text: str) -> int: ...

    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    """Lazy-loading local FastEmbed wrapper with BGE query/passage separation."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", dim: int = 384) -> None:
        self._model_name = model_name
        self._dim = dim
        self._model: Any = None
        self._count_tokenizer: Any = None
        self._load_lock = threading.Lock()

    @property
    def dim(self) -> int:
        return self._dim

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    model: Any = TextEmbedding(model_name=self._model_name)
                    # Clone tokenizer without FastEmbed's 512-token truncation so count_tokens()
                    # reports true token lengths for chunking and 2,000-token context budgets.
                    raw_tok = model.model.tokenizer
                    count_tok = type(raw_tok).from_str(raw_tok.to_str())
                    count_tok.no_truncation()
                    count_tok.no_padding()
                    self._count_tokenizer = count_tok
                    self._model = model
        return self._model

    def count_tokens(self, text: str) -> int:
        self._ensure_loaded()
        return len(self._count_tokenizer.encode(text, add_special_tokens=False).ids)

    def _check_dim(self, vec: list[float]) -> list[float]:
        if len(vec) != self._dim:
            raise ConfigError(
                f"Embedding model '{self._model_name}' returned {len(vec)} dimensions, "
                f"but LODESTAR_EMBEDDING_DIM is set to {self._dim}."
            )
        return vec

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_loaded()
        return [self._check_dim(vec.tolist()) for vec in model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        model = self._ensure_loaded()
        vec = next(iter(model.query_embed([text])))
        return self._check_dim([float(x) for x in vec.tolist()])


class FakeEmbedder:
    """Deterministic hash-based unit-normalized embedder for offline tests."""

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = [t.strip(".,!?:;\"'()").lower() for t in text.split() if t.strip()]
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)
