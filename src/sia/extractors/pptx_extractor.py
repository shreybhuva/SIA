"""Minimal deterministic PPTX extractor preserving slide text, tables, charts, and speaker notes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pptx import Presentation
from pydantic import BaseModel, Field

from sia.extractors.base import ExtractedSeed, compute_file_hash, sanitize_compact_text
from sia.llm.ports import ToolDefinition


class SlideRangeArgs(BaseModel):
    """Arguments for inspecting a bounded range of slides inside a large deck."""

    start_slide: int = Field(ge=1, description="1-based start slide number")
    end_slide: int = Field(ge=1, description="1-based inclusive end slide number")


def _extract_slide_blocks(slide: Any, index: int) -> tuple[str, bool]:
    """Render one slide (title, shapes, tables, charts, speaker notes) to compact text."""
    lines: list[str] = []
    title_text = ""
    if slide.shapes.title is not None and slide.shapes.title.text:
        title_text = " ".join(slide.shapes.title.text.split())

    header = f"--- Slide {index}" + (f": {title_text} ---" if title_text else " ---")
    lines.append(header)

    for shape in slide.shapes:
        if shape == slide.shapes.title:
            continue
        if shape.has_text_frame:
            for para in shape.text_frame.paragraphs:
                txt = " ".join(para.text.split())
                if txt:
                    lines.append(f"  {txt}")
        if shape.has_table:
            for row in shape.table.rows:
                cells = [" ".join(cell.text.split()) for cell in row.cells]
                if any(cells):
                    lines.append("  | " + " | ".join(cells) + " |")
        if shape.has_chart:
            chart = shape.chart
            if chart.has_title and chart.chart_title.has_text_frame:
                chart_title = " ".join(chart.chart_title.text_frame.text.split())
                if chart_title:
                    lines.append(f"  [Chart]: {chart_title}")

    has_notes = False
    if slide.has_notes_slide:
        notes_frame = slide.notes_slide.notes_text_frame
        if notes_frame and notes_frame.text:
            notes_txt = " ".join(notes_frame.text.split())
            if notes_txt:
                has_notes = True
                lines.append(f"  [Speaker Notes]: {notes_txt}")

    return "\n".join(lines), has_notes


def extract_slide_range(pptx_path: Path, start_slide: int, end_slide: int) -> str:
    """Extract formatted text for 1-based slide slice `[start_slide, end_slide]`."""
    prs = Presentation(str(pptx_path))
    total = len(prs.slides)
    lo = max(1, start_slide)
    hi = min(total, max(lo, end_slide))
    chunks: list[str] = []
    for idx in range(lo, hi + 1):
        block, _ = _extract_slide_blocks(prs.slides[idx - 1], idx)
        chunks.append(block)
    return "\n\n".join(chunks)


def make_slide_range_tool(pptx_path: Path) -> ToolDefinition:
    """Create a read-only `read_slides` tool so `DeckSubagent` can inspect truncated decks."""

    def _handler(args: BaseModel) -> str:
        parsed = SlideRangeArgs.model_validate(args)
        span = min(parsed.end_slide, parsed.start_slide + 14)
        text, _ = sanitize_compact_text(
            extract_slide_range(pptx_path, parsed.start_slide, span),
            max_chars=8000,
        )
        return text

    return ToolDefinition(
        name="read_slides",
        description=(
            "Read a specific 1-based slide range (up to 15 slides) including speaker notes."
        ),
        parameters_schema=SlideRangeArgs,
        handler=_handler,
    )


def extract_pptx(
    path: Path,
    *,
    source_location: str,
    max_chars: int = 14000,
) -> ExtractedSeed:
    """Extract compact text, speaker notes, and deterministic counts from a `.pptx` deck."""
    prs = Presentation(str(path))
    slide_blocks: list[str] = []
    any_notes = False
    for idx, slide in enumerate(prs.slides, start=1):
        block, has_notes = _extract_slide_blocks(slide, idx)
        any_notes = any_notes or has_notes
        slide_blocks.append(block)

    slide_count = len(prs.slides)
    header = (
        f"Source Location: {source_location}\n"
        f"File Name: {path.name}\n"
        f"Asset Type: deck\n"
        f"Slide Count: {slide_count}\n"
        f"Has Speaker Notes: {any_notes}\n\n"
    )
    raw_body = "\n\n".join(slide_blocks)
    compact_body, truncated = sanitize_compact_text(raw_body, max_chars=max_chars)
    return ExtractedSeed(
        asset_type="deck",
        file_name=path.name,
        source_location=source_location,
        local_path=str(path),
        content_hash=compute_file_hash(path),
        compact_text=header + compact_body,
        attachments=[],
        deterministic_specific={
            "slide_count": slide_count,
            "has_speaker_notes": any_notes,
            "language": "en",
        },
        total_units=slide_count,
        truncated=truncated,
    )
