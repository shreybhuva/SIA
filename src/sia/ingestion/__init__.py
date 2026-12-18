"""Ingestion Copilot package (crawler, orchestrator, 3 subagents, lineage, and service)."""

from sia.ingestion.crawler import DiscoveredAsset, discover_assets, render_tree_skeleton
from sia.ingestion.lineage import propose_relationships
from sia.ingestion.orchestrator import IngestionOrchestrator
from sia.ingestion.service import IngestionService, build_embedding_text, compute_review_diffs
from sia.ingestion.taxonomy import normalize_metadata

__all__ = [
    "DiscoveredAsset",
    "IngestionOrchestrator",
    "IngestionService",
    "build_embedding_text",
    "compute_review_diffs",
    "discover_assets",
    "normalize_metadata",
    "propose_relationships",
    "render_tree_skeleton",
]
