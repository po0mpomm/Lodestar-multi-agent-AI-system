"""Application configuration loaded from environment and .env."""

from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration; all tunables live here rather than inline constants."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="LODESTAR_",
        extra="ignore",
    )

    openrouter_api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices("OPENROUTER_API_KEY", "LODESTAR_OPENROUTER_API_KEY"),
    )
    primary_model: str = "google/gemma-4-31b-it:free"
    fallback_model: str = "nvidia/nemotron-3-ultra-550b-a55b:free"

    db_path: Path = Path("lodestar.duckdb")
    log_path: Path = Path("logs/routing.jsonl")

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    chunk_target_tokens: int = Field(default=400, ge=50, le=510)
    chunk_overlap_tokens: int = Field(default=60, ge=0, le=256)
    chunk_hard_cap_tokens: int = Field(default=480, ge=64, le=510)

    candidates_k: int = Field(default=20, ge=1, le=100)
    top_k: int = Field(default=5, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1, le=200)
    cosine_threshold: float = Field(default=0.70, ge=-1.0, le=1.0)
    context_budget_tokens: int = Field(default=2000, ge=200, le=16000)
    query_cache_size: int = Field(default=256, ge=0, le=4096)

    model_timeout_s: float = Field(default=30.0, gt=0.0, le=120.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    rpm_limit: int = Field(default=15, ge=1, le=120)
    daily_budget: int = Field(default=50, ge=0, le=10000)
    max_tool_iterations: int = Field(default=3, ge=1, le=10)
    classifier_confidence_min: float = Field(default=0.6, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_chunk_bounds(self) -> Settings:
        if self.chunk_overlap_tokens >= self.chunk_target_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_target_tokens")
        if self.chunk_target_tokens > self.chunk_hard_cap_tokens:
            raise ValueError("chunk_target_tokens must not exceed chunk_hard_cap_tokens")
        return self
