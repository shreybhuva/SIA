"""Asset extraction dispatcher routing decks, PDFs, and code repositories."""

from __future__ import annotations

from pathlib import Path

from sia.config import Settings
from sia.extractors.base import ExtractedSeed
from sia.extractors.pdf_extractor import extract_pdf
from sia.extractors.pptx_extractor import extract_pptx
from sia.extractors.repo_tools import build_repo_seed
from sia.schemas import AssetType


def extract_asset(
    local_path: Path,
    *,
    source_location: str,
    asset_type: AssetType | None = None,
    settings: Settings | None = None,
) -> ExtractedSeed:
    """Dispatch `local_path` to the appropriate deterministic extractor."""
    inferred_type = asset_type
    if inferred_type is None:
        if local_path.is_dir():
            inferred_type = "repo"
        elif local_path.suffix.lower() == ".pptx":
            inferred_type = "deck"
        elif local_path.suffix.lower() == ".pdf":
            inferred_type = "pdf"
        else:
            raise ValueError(f"Unsupported asset path '{local_path}'")

    compact_chars = settings.compact_max_chars if settings else 14000
    repo_chars = settings.repo_seed_max_chars if settings else 12000
    scanned_thresh = settings.scanned_chars_per_page_threshold if settings else 50.0

    if inferred_type == "deck":
        return extract_pptx(local_path, source_location=source_location, max_chars=compact_chars)
    if inferred_type == "pdf":
        return extract_pdf(
            local_path,
            source_location=source_location,
            max_chars=compact_chars,
            scanned_threshold=scanned_thresh,
        )
    if inferred_type == "repo":
        return build_repo_seed(local_path, source_location=source_location, max_chars=repo_chars)
    raise ValueError(f"Unsupported asset_type: {inferred_type}")
