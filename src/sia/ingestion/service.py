"""Public IngestionService facade shared cleanly by CLI, Streamlit UI, and future APIs."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from sia.config import Settings
from sia.ingestion.orchestrator import IngestionOrchestrator
from sia.ingestion.taxonomy import normalize_metadata
from sia.llm.ports import ChatPort, EmbedPort
from sia.observability.tracer import TraceRecorder
from sia.schemas import (
    AssetRecord,
    AssetRelationship,
    AssetType,
    HumanReviewEdit,
    IngestionBatchSummary,
    IngestionDraft,
)
from sia.store.db import AssetStore


def build_embedding_text(draft: IngestionDraft | AssetRecord) -> str:
    """Build canonical dense-embedding text uniting metadata and compact content summary."""
    c = draft.common
    b = draft.business_context
    parts = [
        f"Title: {c.title}",
        f"Type: {c.asset_type} ({b.asset_purpose})",
        f"ER: {c.er_number or 'None'} | Region: {c.region}",
        f"Industry: {'; '.join(b.industry)}",
        f"Solution Area: {'; '.join(b.solution_area)}",
        f"Persona: {'; '.join(b.persona)}",
        f"Customer: {b.customer or 'None'}",
        f"Problem: {b.business_problem}",
        f"Outcomes: {'; '.join(b.outcomes)}",
        f"Technology: {'; '.join(b.technology)}",
        f"Summary: {draft.compact_summary}",
    ]
    return "\n".join(parts)


def compute_review_diffs(
    original: IngestionDraft,
    updated: IngestionDraft,
    *,
    editor: str,
) -> list[HumanReviewEdit]:
    """Compute field-level diffs across 3-block metadata for auditability and edit-rate eval."""
    edits: list[HumanReviewEdit] = []

    def _diff_dicts(prefix: str, old_d: dict[str, Any], new_d: dict[str, Any]) -> None:
        for key in sorted(set(old_d) | set(new_d)):
            old_val = old_d.get(key)
            new_val = new_d.get(key)
            if old_val != new_val:
                edits.append(
                    HumanReviewEdit(
                        edit_id=f"ed-{uuid.uuid4().hex[:12]}",
                        asset_id=original.asset_id,
                        field_path=f"{prefix}.{key}",
                        old_value=old_val,
                        new_value=new_val,
                        editor=editor,
                    )
                )

    _diff_dicts("common", original.common.model_dump(), updated.common.model_dump())
    _diff_dicts(
        "business_context",
        original.business_context.model_dump(),
        updated.business_context.model_dump(),
    )
    _diff_dicts("asset_specific", original.asset_specific, updated.asset_specific)
    return edits


class IngestionService:
    """High-level write-path service decoupling core ingestion from Streamlit/FastAPI/CLI."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: AssetStore,
        chat_port: ChatPort,
        vision_port: ChatPort,
        embed_port: EmbedPort,
        tracer: TraceRecorder | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._embed = embed_port
        self._tracer = tracer
        self._orchestrator = IngestionOrchestrator(
            settings=settings,
            store=store,
            chat_port=chat_port,
            vision_port=vision_port,
            tracer=tracer,
        )

    def ingest_asset(
        self,
        local_path: Path | str,
        *,
        source_location: str | None = None,
        asset_type: AssetType | None = None,
        er_number: str | None = None,
        access_level: str | None = None,
        owner: str | None = None,
        region: str | None = None,
        related_to: str | None = None,
        force: bool = False,
        auto_approve: bool = False,
        editor: str = "U06",
    ) -> IngestionDraft | AssetRecord | None:
        """Ingest one asset into a `PENDING_REVIEW` draft (or auto-approve for eval runs)."""
        path_obj = Path(local_path).resolve()
        loc = source_location or path_obj.name
        draft, skipped = self._orchestrator.ingest_to_draft(
            path_obj,
            source_location=loc,
            asset_type=asset_type,
            er_number=er_number,
            access_level=access_level,
            owner=owner,
            region=region,
            related_to=related_to,
            force=force,
        )
        if skipped or draft is None:
            return self._store.get_by_source_location(loc)
        if auto_approve:
            return self.approve_draft(draft.asset_id, updated_draft=draft, editor=editor)
        return draft

    def ingest_folder(
        self,
        folder_path: Path | str,
        *,
        source_prefix: str = "",
        force: bool = False,
        auto_approve: bool = False,
        editor: str = "U06",
    ) -> IngestionBatchSummary:
        """Incrementally crawl and ingest a directory tree using 3-tier repo detection."""
        root = Path(folder_path).resolve()
        discovered = self._orchestrator.crawl_folder(root, source_prefix=source_prefix)
        summary = IngestionBatchSummary(scanned_assets=len(discovered))

        for unit in discovered:
            try:
                draft, skipped = self._orchestrator.ingest_to_draft(
                    unit.local_path,
                    source_location=unit.source_location,
                    asset_type=unit.asset_type,
                    force=force,
                )
                if skipped:
                    summary.skipped_unchanged += 1
                    continue
                if draft is None:
                    continue
                summary.drafted += 1
                summary.asset_ids.append(draft.asset_id)
                if auto_approve:
                    self.approve_draft(draft.asset_id, updated_draft=draft, editor=editor)
                    summary.approved += 1
            except Exception as exc:
                summary.failed += 1
                summary.errors[unit.source_location] = f"{type(exc).__name__}: {exc}"

        return summary

    def list_pending_drafts(self) -> list[IngestionDraft]:
        return self._store.list_pending_drafts()

    def get_draft(self, asset_id: str) -> IngestionDraft | None:
        return self._store.get_draft(asset_id)

    def list_assets(self, *, approved_only: bool = False) -> list[AssetRecord]:
        return self._store.list_assets(review_status="APPROVED" if approved_only else None)

    def approve_draft(
        self,
        asset_id: str,
        *,
        updated_draft: IngestionDraft | None = None,
        editor: str = "U06",
    ) -> AssetRecord:
        """Persist human review diffs, commit approved asset, relationships, and embeddings."""
        original = self._store.get_draft(asset_id)
        if original is None:
            raise ValueError(f"Draft '{asset_id}' not found.")

        final_draft = (updated_draft or original).model_copy(deep=True)
        norm_common, norm_business = normalize_metadata(
            final_draft.common, final_draft.business_context
        )
        final_draft.common = norm_common
        final_draft.business_context = norm_business

        # Mirror accepted variant/supersedes links onto `common` convenience fields.
        accepted_edges: list[AssetRelationship] = []
        for cand in final_draft.candidate_relationships:
            if not cand.accepted:
                continue
            accepted_edges.append(
                AssetRelationship(
                    source_id=cand.source_id,
                    relationship=cand.relationship,
                    target_id=cand.target_id,
                    confidence=cand.confidence,
                    rationale=cand.rationale,
                )
            )
            if cand.source_id == asset_id and cand.relationship == "VARIANT_OF":
                final_draft.common = final_draft.common.model_copy(
                    update={"variant_of": cand.target_id}
                )
            elif cand.source_id == asset_id and cand.relationship == "SUPERSEDES":
                final_draft.common = final_draft.common.model_copy(
                    update={"supersedes": cand.target_id}
                )

        edits = compute_review_diffs(original, final_draft, editor=editor)
        trace_id = final_draft.trace_id or (
            self._tracer.new_trace_id("commit") if self._tracer else "commit-0"
        )

        embed_doc = build_embedding_text(final_draft)
        if self._tracer:
            with self._tracer.step(
                trace_id=trace_id,
                flow="ingestion",
                subject=asset_id,
                step_name="embed_and_commit",
                tool_or_model=self._embed.model_id,
            ) as handle:
                vectors, usage = self._embed.embed([embed_doc])
                handle.record_usage(
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                    actual_cost_usd=usage.actual_cost_usd,
                    model=usage.model_used,
                )
        else:
            vectors, _ = self._embed.embed([embed_doc])

        return self._store.commit_approval(
            final_draft,
            editor=editor,
            edits=edits,
            relationships=accepted_edges,
            embedding=(self._embed.model_id, vectors[0]),
        )

    def reject_draft(self, asset_id: str, *, editor: str = "U06") -> None:
        """Mark a pending draft as `REJECTED` so it never enters Discovery."""
        draft = self._store.get_draft(asset_id)
        if draft is None:
            raise ValueError(f"Draft '{asset_id}' not found.")
        rejected = draft.model_copy(update={"review_status": "REJECTED"})
        self._store.save_draft(rejected)

    def reindex_embeddings(self) -> int:
        """Re-compute vectors for all APPROVED assets using the active `EmbedPort`."""
        approved = self._store.list_assets(review_status="APPROVED")
        if not approved:
            return 0
        texts = [build_embedding_text(asset) for asset in approved]
        vectors, _ = self._embed.embed(texts)
        for asset, vec in zip(approved, vectors, strict=True):
            self._store.upsert_embedding(
                asset_id=asset.asset_id, model_id=self._embed.model_id, vector=vec
            )
        return len(approved)
