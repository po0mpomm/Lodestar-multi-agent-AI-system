"""Process-safe, secret-redacting JSONL routing and observability log with rotation."""

from __future__ import annotations

import json
import re
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filelock import FileLock

MAX_LOG_BYTES = 5 * 1024 * 1024
_LOG_LOCK = threading.Lock()
_SECRET_RE = re.compile(
    r"(?:\bsk-(?:or-v1-)?[A-Za-z0-9_-]{12,}\b"
    r"|\bghp_[A-Za-z0-9]{20,}\b"
    r"|\bAIza[A-Za-z0-9_-]{20,}\b"
    r"|(?<=Bearer )[A-Za-z0-9._-]{12,}"
    r"|(?<=api_key=)[A-Za-z0-9._-]{12,})",
    re.IGNORECASE,
)


def _redact(obj: Any) -> Any:
    if isinstance(obj, str):
        return _SECRET_RE.sub("[REDACTED]", obj)
    if isinstance(obj, list):
        return [_redact(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _redact(v) for k, v in obj.items()}
    return obj


def append_routing_log(log_path: Path, entry: dict[str, Any]) -> None:
    """Append one redacted JSON line to the routing log, rotating if >= MAX_LOG_BYTES."""
    payload = {"timestamp": datetime.now(UTC).isoformat(), **_redact(entry)}
    line = json.dumps(payload, ensure_ascii=False) + "\n"

    with _LOG_LOCK:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(f"{log_path}.lock", timeout=5.0):
            if log_path.exists() and log_path.stat().st_size >= MAX_LOG_BYTES:
                rotated = log_path.with_suffix(".jsonl.1")
                if rotated.exists():
                    rotated.unlink()
                log_path.rename(rotated)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
