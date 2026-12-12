"""Domain error hierarchy mapped to user-facing messages at the CLI boundary."""

from __future__ import annotations


class LodestarError(Exception):
    """Base error for all predictable Lodestar failures."""


class ConfigError(LodestarError):
    """Invalid or missing runtime configuration."""


class IndexEmptyError(LodestarError):
    """Raised when retrieval runs against an unpopulated knowledge base."""


class DatabaseLockError(LodestarError):
    """Raised when DuckDB file lock is held by an incompatible connection."""


class ExtensionError(LodestarError):
    """Raised when a required DuckDB extension cannot be loaded."""


class ModelUnavailableError(LodestarError):
    """Raised when primary and fallback LLM calls fail or time out."""


class BudgetExceededError(LodestarError):
    """Raised when the configured daily LLM request budget is exhausted."""


class ToolInputError(LodestarError):
    """Raised on invalid or unsafe tool inputs."""


class DocumentNotFoundError(LodestarError):
    """Raised when lookup_document cannot match an indexed document."""
