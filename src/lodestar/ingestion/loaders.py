"""Document loaders for plain text, markdown, and text-based PDF files."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from lodestar.errors import ToolInputError
from lodestar.schemas import Section

logger = logging.getLogger(__name__)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_HYPHEN_BREAK_RE = re.compile(r"([a-z])-\n([a-z])")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def _normalise_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def load_text(path: Path) -> tuple[str, list[Section]]:
    text = _normalise_text(path.read_text(encoding="utf-8-sig", errors="replace"))
    title = path.stem.replace("_", " ").replace("-", " ").strip()
    if not text:
        return title, []
    return title, [Section(locator="body", text=text)]


def load_markdown(path: Path) -> tuple[str, list[Section]]:
    raw = (
        path.read_text(encoding="utf-8-sig", errors="replace")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    stack: list[tuple[int, str]] = []
    sections: list[Section] = []
    buf: list[str] = []
    doc_title: str | None = None

    def flush() -> None:
        content = _normalise_text("\n".join(buf))
        buf.clear()
        if not content:
            return
        locator = " > ".join(h for _, h in stack) if stack else "intro"
        sections.append(Section(locator=locator, text=content))

    fence_char: str | None = None
    fence_len = 0

    for line in raw.split("\n"):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence_char is None:
                fence_char, fence_len = marker[0], len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                fence_char, fence_len = None, 0
            buf.append(line)
            continue

        match = _HEADING_RE.match(line) if fence_char is None else None
        if match:
            flush()
            level = len(match.group(1))
            heading = match.group(2).strip()
            if level == 1 and doc_title is None:
                doc_title = heading
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
        else:
            buf.append(line)
    flush()

    title = doc_title or path.stem.replace("_", " ").replace("-", " ").strip()
    return title, sections


def load_pdf(path: Path) -> tuple[str, list[Section]]:
    try:
        reader = PdfReader(str(path))
        meta_title = getattr(reader.metadata, "title", None) if reader.metadata else None
        title = (
            str(meta_title).strip()
            if meta_title and str(meta_title).strip()
            else path.stem.replace("_", " ").replace("-", " ").strip()
        )
        sections: list[Section] = []
        for idx, page in enumerate(reader.pages, start=1):
            extracted = _normalise_text(page.extract_text() or "")
            if not extracted:
                logger.warning("PDF page %d in %s yielded no extractable text.", idx, path.name)
                continue
            sections.append(Section(locator=f"page {idx}", text=extracted))
    except (PdfReadError, OSError, ValueError) as exc:
        raise ToolInputError(f"Failed to read PDF '{path.name}': {exc}") from exc
    return title, sections


LoaderFn = Callable[[Path], tuple[str, list[Section]]]

LOADERS: dict[str, LoaderFn] = {
    ".txt": load_text,
    ".md": load_markdown,
    ".markdown": load_markdown,
    ".pdf": load_pdf,
}


def load_document(path: Path) -> tuple[str, list[Section]]:
    """Load a supported document into a title and ordered sections."""
    suffix = path.suffix.lower()
    loader = LOADERS.get(suffix)
    if loader is None:
        supported = ", ".join(sorted(LOADERS))
        raise ToolInputError(
            f"Unsupported file type '{suffix}' for {path.name}. Supported: {supported}"
        )
    return loader(path)
