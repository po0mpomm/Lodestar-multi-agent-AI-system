"""Unit tests for plain-text, Markdown, and PDF document loaders."""

from __future__ import annotations

from pathlib import Path

import pytest

from lodestar.errors import ToolInputError
from lodestar.ingestion.loaders import _normalise_text, load_document, load_markdown, load_pdf


def test_normalise_text_only_dehyphenates_lowercase_word_wraps() -> None:
    assert _normalise_text("im-\nproved in Q3-\n2025") == "improved in Q3-\n2025"


def test_load_markdown_ignores_headings_inside_fenced_code_blocks(tmp_path: Path) -> None:
    mdp = tmp_path / "code.md"
    mdp.write_text(
        "# Real Title\n\nIntro.\n\n```python\n# fake heading\nx = 1\n```\n\n## Next\n\nBody.\n",
        encoding="utf-8",
    )
    title, sections = load_markdown(mdp)
    assert title == "Real Title"
    assert [s.locator for s in sections] == ["Real Title", "Real Title > Next"]


def test_load_pdf_raises_tool_input_error_on_corrupt_file(tmp_path: Path) -> None:
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a real pdf")
    with pytest.raises(ToolInputError):
        load_pdf(bad_pdf)

    unsupported = tmp_path / "archive.zip"
    unsupported.write_bytes(b"PK")
    with pytest.raises(ToolInputError):
        load_document(unsupported)
