"""Deterministic PDF text extractor with low-text scan detection for multimodal fallback."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from pypdf import PdfReader

from sia.extractors.base import ExtractedSeed, compute_file_hash, sanitize_compact_text
from sia.llm.ports import Attachment

SCANNED_CHARS_PER_PAGE_THRESHOLD = 50.0


def _extract_with_pypdf(path: Path) -> tuple[int, list[str]]:
    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return len(reader.pages), pages


def _extract_with_pdftotext(path: Path) -> str:
    """Fallback text extraction via poppler `pdftotext` when available on system."""
    if shutil.which("pdftotext") is None:
        return ""
    proc = subprocess.run(
        ["pdftotext", str(path), "-"],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return ""
    return proc.stdout.strip()


def extract_pdf(
    path: Path,
    *,
    source_location: str,
    max_chars: int = 14000,
    scanned_threshold: float = SCANNED_CHARS_PER_PAGE_THRESHOLD,
) -> ExtractedSeed:
    """Extract PDF text deterministically and attach raw PDF when page text is scanned/empty."""
    page_count, pages = _extract_with_pypdf(path)
    joined = "\n\n".join(
        f"--- Page {idx} ---\n{text}" for idx, text in enumerate(pages, start=1) if text
    )

    non_ws_chars = sum(len("".join(p.split())) for p in pages)
    chars_per_page = non_ws_chars / max(1, page_count)

    # Belt-and-suspenders check with pdftotext before classifying as scanned.
    if chars_per_page < scanned_threshold:
        fallback_txt = _extract_with_pdftotext(path)
        fallback_chars = len("".join(fallback_txt.split()))
        if fallback_chars / max(1, page_count) >= scanned_threshold:
            joined = fallback_txt
            chars_per_page = fallback_chars / max(1, page_count)

    scanned = chars_per_page < scanned_threshold
    header = (
        f"Source Location: {source_location}\n"
        f"File Name: {path.name}\n"
        f"Asset Type: pdf\n"
        f"Page Count: {page_count}\n"
        f"Scanned Image-Only PDF: {scanned}\n\n"
    )

    attachments: list[Attachment] = []
    truncated = False
    if scanned:
        attachments.append(Attachment(path=path, mime_type="application/pdf", kind="pdf"))
        compact_body = (
            "[This PDF has little or no embedded text layer and is attached for visual/PDF "
            "reading. Extract all business context, customer, metrics, and outcomes directly.]"
        )
    else:
        compact_body, truncated = sanitize_compact_text(joined, max_chars=max_chars)

    return ExtractedSeed(
        asset_type="pdf",
        file_name=path.name,
        source_location=source_location,
        local_path=str(path),
        content_hash=compute_file_hash(path),
        compact_text=header + compact_body,
        attachments=attachments,
        deterministic_specific={
            "page_count": page_count,
            "scanned": scanned,
            "language": "en",
        },
        total_units=page_count,
        truncated=truncated,
    )
