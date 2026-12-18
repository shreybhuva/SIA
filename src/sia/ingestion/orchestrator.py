"""Ingestion Orchestrator coordinating crawler, 3 subagents, lineage proposal, and draft storage."""

from __future__ import annotations

from pathlib import Path

from sia.config import Settings
from sia.extractors import extract_asset
from sia.ingestion.crawler import DiscoveredAsset, discover_assets
from sia.ingestion.lineage import propose_relationships
from sia.ingestion.workers import draft_with_subagent, resolve_repo_boundaries_with_llm
from sia.llm.ports import ChatPort
from sia.observability.tracer import TraceRecorder
from sia.schemas import AssetType, IngestionDraft
from sia.store.db import AssetStore


class IngestionOrchestrator:
    """Coordinates incremental asset discovery, subagent extraction, and lineage proposal."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: AssetStore,
        chat_port: ChatPort,
        vision_port: ChatPort,
        tracer: TraceRecorder | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._chat = chat_port
        self._vision = vision_port
        self._tracer = tracer

    def crawl_folder(self, root_dir: Path, *, source_prefix: str = "") -> list[DiscoveredAsset]:
        """Discover asset units under `root_dir` using 3-tier repo-root boundary resolution."""
        trace_id = self._tracer.new_trace_id("crawl") if self._tracer else "crawl-0"

        def _resolver(subtree_root: Path, tree_skeleton: str) -> list[str]:
            return resolve_repo_boundaries_with_llm(
                subtree_root=subtree_root,
                tree_skeleton=tree_skeleton,
                chat_port=self._chat,
                settings=self._settings,
                tracer=self._tracer,
                trace_id=trace_id,
            )

        if self._tracer is None:
            return discover_assets(
                root_dir,
                source_prefix=source_prefix,
                resolve_repo_boundaries=_resolver,
            )

        with self._tracer.step(
            trace_id=trace_id,
            flow="ingestion",
            subject=str(root_dir),
            step_name="crawl_discover",
            tool_or_model="3-tier-crawler",
        ):
            return discover_assets(
                root_dir,
                source_prefix=source_prefix,
                resolve_repo_boundaries=_resolver,
            )

    def ingest_to_draft(
        self,
        local_path: Path,
        *,
        source_location: str,
        asset_type: AssetType | None = None,
        er_number: str | None = None,
        access_level: str | None = None,
        owner: str | None = None,
        region: str | None = None,
        related_to: str | None = None,
        force: bool = False,
    ) -> tuple[IngestionDraft | None, bool]:
        """Run incremental extraction, subagent drafting, and lineage proposal.

        Returns `(draft, skipped_unchanged)`. When `skipped_unchanged=True`, no LLM or
        embedding calls were made because an approved record with identical `content_hash` exists.
        """
        existing = self._store.get_by_source_location(source_location)
        trace_id = self._tracer.new_trace_id("ing") if self._tracer else "ing-0"

        if self._tracer:
            with self._tracer.step(
                trace_id=trace_id,
                flow="ingestion",
                subject=source_location,
                step_name="deterministic_extract",
                tool_or_model="extractors",
            ):
                seed = extract_asset(
                    local_path,
                    source_location=source_location,
                    asset_type=asset_type,
                    settings=self._settings,
                )
        else:
            seed = extract_asset(
                local_path,
                source_location=source_location,
                asset_type=asset_type,
                settings=self._settings,
            )

        if (
            not force
            and existing is not None
            and existing.review_status == "APPROVED"
            and existing.content_hash == seed.content_hash
        ):
            if self._tracer:
                self._tracer.emit(
                    trace_id=trace_id,
                    flow="ingestion",
                    subject=existing.asset_id,
                    step_name="incremental_skip",
                    tool_or_model="content_hash",
                    status="skipped",
                    details={"source_location": source_location},
                )
            return None, True

        asset_id = existing.asset_id if existing is not None else self._store.next_asset_id()
        draft = draft_with_subagent(
            asset_id=asset_id,
            seed=seed,
            chat_port=self._chat,
            vision_port=self._vision,
            settings=self._settings,
            tracer=self._tracer,
            trace_id=trace_id,
            user_hints={
                "er_number": er_number,
                "access_level": access_level,
                "owner": owner,
                "region": region,
            },
        )

        # Query only stored catalog assets (never gold/) to propose candidate lineage edges.
        catalog_assets = self._store.list_assets(review_status="APPROVED")
        draft.candidate_relationships = propose_relationships(
            draft,
            catalog_assets,
            explicit_related_to=related_to,
        )
        # If variant_of or supersedes was proposed on this draft, mirror convenience link on common.
        for cand in draft.candidate_relationships:
            if cand.source_id == draft.asset_id and cand.relationship == "VARIANT_OF":
                draft.common = draft.common.model_copy(update={"variant_of": cand.target_id})
            elif cand.source_id == draft.asset_id and cand.relationship == "SUPERSEDES":
                draft.common = draft.common.model_copy(update={"supersedes": cand.target_id})

        self._store.save_draft(draft)
        return draft, False
