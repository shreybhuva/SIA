"""Deterministic minimal asset extractors and safe read-only repo tools."""

from sia.extractors.base import (
    ExtractedSeed,
    compute_file_hash,
    compute_repo_hash,
    sanitize_compact_text,
)
from sia.extractors.dispatcher import extract_asset
from sia.extractors.pdf_extractor import extract_pdf
from sia.extractors.pptx_extractor import extract_pptx, make_slide_range_tool
from sia.extractors.repo_tools import build_repo_seed, iter_repo_files, make_repo_tools

__all__ = [
    "ExtractedSeed",
    "build_repo_seed",
    "compute_file_hash",
    "compute_repo_hash",
    "extract_asset",
    "extract_pdf",
    "extract_pptx",
    "iter_repo_files",
    "make_repo_tools",
    "make_slide_range_tool",
    "sanitize_compact_text",
]
