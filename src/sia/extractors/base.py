"""Base extraction contracts, hashing utilities, and text compaction helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from sia.llm.ports import Attachment
from sia.schemas import AssetType

IGNORED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".dart_tool",
        "build",
        "dist",
        ".next",
        "coverage",
    }
)


class ExtractedSeed(BaseModel):
    """Compact deterministic representation of an asset prior to LLM subagent calls."""

    asset_type: AssetType
    file_name: str
    source_location: str
    local_path: str
    content_hash: str
    compact_text: str
    attachments: list[Attachment] = Field(default_factory=list)
    deterministic_specific: dict[str, Any] = Field(default_factory=dict)
    total_units: int = 0
    truncated: bool = False


def compute_file_hash(path: Path) -> str:
    """Compute SHA-256 hex digest of a single file using streaming reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_repo_hash(repo_root: Path, files: list[Path] | None = None) -> str:
    """Compute deterministic SHA-256 digest over sorted repo relative paths and file bytes."""
    hasher = hashlib.sha256()
    candidates = (
        files
        if files is not None
        else sorted(
            p
            for p in repo_root.rglob("*")
            if p.is_file()
            and not any(part in IGNORED_DIRS for part in p.relative_to(repo_root).parts)
        )
    )
    for file_path in sorted(candidates):
        rel = file_path.relative_to(repo_root).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(file_path.read_bytes())
        hasher.update(b"\x00")
    return hasher.hexdigest()


def sanitize_compact_text(text: str, max_chars: int = 14000) -> tuple[str, bool]:
    """Bound prompt text size while preserving head and tail context if truncated."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned, False
    head_len = int(max_chars * 0.7)
    tail_len = max_chars - head_len - 80
    omitted = len(cleaned) - head_len - max(0, tail_len)
    bounded = (
        f"{cleaned[:head_len].rstrip()}\n\n"
        f"... [truncated {omitted} chars; use inspection tool for middle sections] ...\n\n"
        f"{cleaned[-tail_len:].lstrip() if tail_len > 0 else ''}"
    )
    return bounded.strip(), True
