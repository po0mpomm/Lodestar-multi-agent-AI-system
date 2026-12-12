"""Unit tests for secret-redacting, rotating JSONL routing logs."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from lodestar.routing_log import append_routing_log


def test_routing_log_redacts_api_keys_and_bearer_tokens(tmp_path: Path) -> None:
    log_path = tmp_path / "routing.jsonl"
    append_routing_log(
        log_path,
        {
            "request_id": "abc",
            "error": (
                "Auth failed with sk-or-v1-secretkey1234567890 "
                "Bearer supersecrettoken12345 api_key=anothersecret12345"
            ),
        },
    )
    raw = log_path.read_text(encoding="utf-8")
    assert "secretkey1234567890" not in raw
    assert "supersecrettoken12345" not in raw
    assert "anothersecret12345" not in raw
    assert "[REDACTED]" in raw
    assert json.loads(raw)["request_id"] == "abc"


def test_routing_log_rotates_when_exceeding_max_bytes(tmp_path: Path) -> None:
    log_path = tmp_path / "routing.jsonl"
    with patch("lodestar.routing_log.MAX_LOG_BYTES", 50):
        append_routing_log(log_path, {"request_id": "r1", "note": "x" * 60})
        append_routing_log(log_path, {"request_id": "r2", "note": "second"})
    assert (tmp_path / "routing.jsonl.1").exists()
    assert log_path.exists()
