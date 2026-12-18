"""SQLite persistent store for assets, drafts, review diffs, lineage, FTS5, and vectors."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from sia.schemas import (
    AgentTraceStep,
    AssetRecord,
    AssetRelationship,
    BusinessContext,
    CandidateRelationship,
    CommonMetadata,
    ContentGapRecord,
    FieldAnnotation,
    HumanReviewEdit,
    IngestionDraft,
    ReviewStatus,
    utc_now_iso,
)
from sia.store.fts import FTSIndex
from sia.store.lineage_store import LineageStore
from sia.store.vector_index import VectorIndex


class AssetStore:
    """Transactional SQLite store shared by Ingestion Copilot, Discovery Copilot, and Telemetry."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self.conn.close()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS assets (
                    asset_id TEXT PRIMARY KEY,
                    source_location TEXT UNIQUE NOT NULL,
                    er_number TEXT,
                    title TEXT NOT NULL,
                    asset_type TEXT NOT NULL,
                    region TEXT NOT NULL,
                    access_level TEXT NOT NULL,
                    allowed_groups_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    review_status TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    compact_summary TEXT NOT NULL,
                    common_json TEXT NOT NULL,
                    business_context_json TEXT NOT NULL,
                    asset_specific_json TEXT NOT NULL,
                    field_annotations_json TEXT NOT NULL,
                    candidate_relationships_json TEXT NOT NULL,
                    trace_id TEXT NOT NULL DEFAULT '',
                    approved_by TEXT,
                    approved_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_assets_review ON assets(review_status)"
            )
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_assets_er ON assets(er_number)")
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS review_edits (
                    edit_id TEXT PRIMARY KEY,
                    asset_id TEXT NOT NULL,
                    field_path TEXT NOT NULL,
                    old_value_json TEXT,
                    new_value_json TEXT,
                    editor TEXT NOT NULL,
                    edited_at TEXT NOT NULL
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    step_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    flow TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    step_name TEXT NOT NULL,
                    tool_or_model TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    actual_cost_usd REAL NOT NULL,
                    estimated_equivalent_cost_usd REAL NOT NULL,
                    status TEXT NOT NULL,
                    fallback_from TEXT,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_traces_trace ON traces(trace_id)")
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS content_gaps (
                    gap_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    decomposed_filters_json TEXT NOT NULL,
                    top_score REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            FTSIndex.ensure_schema(self.conn)
            VectorIndex.ensure_schema(self.conn)
            LineageStore.ensure_schema(self.conn)

    def next_asset_id(self) -> str:
        """Allocate the next sequential `SIA-0001` identifier."""
        rows = self.conn.execute("SELECT asset_id FROM assets").fetchall()
        max_num = 0
        for row in rows:
            match = re.search(r"(\d+)$", str(row["asset_id"]))
            if match:
                max_num = max(max_num, int(match.group(1)))
        return f"SIA-{max_num + 1:04d}"

    def get_asset(self, asset_id: str) -> AssetRecord | None:
        row = self.conn.execute("SELECT * FROM assets WHERE asset_id = ?", (asset_id,)).fetchone()
        return self._row_to_asset(row) if row else None

    def get_by_source_location(self, source_location: str) -> AssetRecord | None:
        row = self.conn.execute(
            "SELECT * FROM assets WHERE source_location = ?", (source_location,)
        ).fetchone()
        return self._row_to_asset(row) if row else None

    def get_draft(self, asset_id: str) -> IngestionDraft | None:
        row = self.conn.execute("SELECT * FROM assets WHERE asset_id = ?", (asset_id,)).fetchone()
        return self._row_to_draft(row) if row else None

    def list_assets(self, *, review_status: ReviewStatus | None = None) -> list[AssetRecord]:
        if review_status is None:
            rows = self.conn.execute("SELECT * FROM assets ORDER BY asset_id ASC").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM assets WHERE review_status = ? ORDER BY asset_id ASC",
                (review_status,),
            ).fetchall()
        return [self._row_to_asset(r) for r in rows]

    def list_pending_drafts(self) -> list[IngestionDraft]:
        rows = self.conn.execute(
            "SELECT * FROM assets WHERE review_status = 'PENDING_REVIEW' ORDER BY updated_at DESC"
        ).fetchall()
        return [self._row_to_draft(r) for r in rows]

    def list_by_er_number(
        self, er_number: str, *, review_status: ReviewStatus | None = "APPROVED"
    ) -> list[AssetRecord]:
        if review_status is None:
            rows = self.conn.execute(
                "SELECT * FROM assets WHERE er_number = ? ORDER BY asset_id ASC",
                (er_number,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM assets WHERE er_number = ? AND review_status = ? "
                "ORDER BY asset_id ASC",
                (er_number, review_status),
            ).fetchall()
        return [self._row_to_asset(r) for r in rows]

    def save_draft(self, draft: IngestionDraft) -> None:
        """Persist or update a `PENDING_REVIEW` draft without exposing it to Discovery."""
        now = utc_now_iso()
        c = draft.common
        annotations_json = json.dumps(
            {k: v.model_dump() for k, v in draft.field_annotations.items()}
        )
        candidates_json = json.dumps([rel.model_dump() for rel in draft.candidate_relationships])
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO assets (
                    asset_id, source_location, er_number, title, asset_type, region,
                    access_level, allowed_groups_json, status, review_status,
                    content_hash, compact_summary, common_json, business_context_json,
                    asset_specific_json, field_annotations_json, candidate_relationships_json,
                    trace_id, approved_by, approved_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
                ON CONFLICT(asset_id) DO UPDATE SET
                    source_location = excluded.source_location,
                    er_number = excluded.er_number,
                    title = excluded.title,
                    asset_type = excluded.asset_type,
                    region = excluded.region,
                    access_level = excluded.access_level,
                    allowed_groups_json = excluded.allowed_groups_json,
                    status = excluded.status,
                    review_status = excluded.review_status,
                    content_hash = excluded.content_hash,
                    compact_summary = excluded.compact_summary,
                    common_json = excluded.common_json,
                    business_context_json = excluded.business_context_json,
                    asset_specific_json = excluded.asset_specific_json,
                    field_annotations_json = excluded.field_annotations_json,
                    candidate_relationships_json = excluded.candidate_relationships_json,
                    trace_id = excluded.trace_id,
                    updated_at = excluded.updated_at
                """,
                (
                    draft.asset_id,
                    c.location,
                    c.er_number,
                    c.title,
                    c.asset_type,
                    c.region,
                    c.access_level,
                    json.dumps(c.allowed_groups),
                    c.status,
                    draft.review_status,
                    draft.content_hash,
                    draft.compact_summary,
                    c.model_dump_json(),
                    draft.business_context.model_dump_json(),
                    json.dumps(draft.asset_specific),
                    annotations_json,
                    candidates_json,
                    draft.trace_id,
                    draft.created_at,
                    now,
                ),
            )

    def commit_approval(
        self,
        draft: IngestionDraft,
        *,
        editor: str,
        edits: list[HumanReviewEdit],
        relationships: list[AssetRelationship],
        embedding: tuple[str, list[float]] | None = None,
    ) -> AssetRecord:
        """Atomically approve an asset, write edit diffs, update lineage, FTS5, and embedding."""
        now = utc_now_iso()
        c = draft.common
        annotations_json = json.dumps(
            {k: v.model_dump() for k, v in draft.field_annotations.items()}
        )
        candidates_json = json.dumps([rel.model_dump() for rel in draft.candidate_relationships])

        record = AssetRecord(
            asset_id=draft.asset_id,
            common=c,
            business_context=draft.business_context,
            asset_specific=draft.asset_specific,
            review_status="APPROVED",
            content_hash=draft.content_hash,
            compact_summary=draft.compact_summary,
            approved_by=editor,
            approved_at=now,
        )

        with self.conn:
            self.conn.execute(
                """
                INSERT INTO assets (
                    asset_id, source_location, er_number, title, asset_type, region,
                    access_level, allowed_groups_json, status, review_status,
                    content_hash, compact_summary, common_json, business_context_json,
                    asset_specific_json, field_annotations_json, candidate_relationships_json,
                    trace_id, approved_by, approved_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'APPROVED', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(asset_id) DO UPDATE SET
                    source_location = excluded.source_location,
                    er_number = excluded.er_number,
                    title = excluded.title,
                    asset_type = excluded.asset_type,
                    region = excluded.region,
                    access_level = excluded.access_level,
                    allowed_groups_json = excluded.allowed_groups_json,
                    status = excluded.status,
                    review_status = 'APPROVED',
                    content_hash = excluded.content_hash,
                    compact_summary = excluded.compact_summary,
                    common_json = excluded.common_json,
                    business_context_json = excluded.business_context_json,
                    asset_specific_json = excluded.asset_specific_json,
                    field_annotations_json = excluded.field_annotations_json,
                    candidate_relationships_json = excluded.candidate_relationships_json,
                    trace_id = excluded.trace_id,
                    approved_by = excluded.approved_by,
                    approved_at = excluded.approved_at,
                    updated_at = excluded.updated_at
                """,
                (
                    draft.asset_id,
                    c.location,
                    c.er_number,
                    c.title,
                    c.asset_type,
                    c.region,
                    c.access_level,
                    json.dumps(c.allowed_groups),
                    c.status,
                    draft.content_hash,
                    draft.compact_summary,
                    c.model_dump_json(),
                    draft.business_context.model_dump_json(),
                    json.dumps(draft.asset_specific),
                    annotations_json,
                    candidates_json,
                    draft.trace_id,
                    editor,
                    now,
                    draft.created_at,
                    now,
                ),
            )

            for edit in edits:
                self.conn.execute(
                    """
                    INSERT INTO review_edits (
                        edit_id, asset_id, field_path, old_value_json,
                        new_value_json, editor, edited_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        edit.edit_id,
                        edit.asset_id,
                        edit.field_path,
                        json.dumps(edit.old_value),
                        json.dumps(edit.new_value),
                        edit.editor,
                        edit.edited_at,
                    ),
                )

            if relationships:
                LineageStore.upsert(self.conn, relationships)
                self._sync_lifecycle_from_edges(relationships)

            FTSIndex.upsert(self.conn, record)
            if embedding is not None:
                model_id, vec = embedding
                VectorIndex.upsert(
                    self.conn, asset_id=draft.asset_id, model_id=model_id, vector=vec
                )

        return record

    def _sync_lifecycle_from_edges(self, relationships: list[AssetRelationship]) -> None:
        """Keep `status`, `superseded_by`, and `variant_of` consistent on committed edges."""
        for rel in relationships:
            if rel.relationship == "SUPERSEDES":
                target = self.get_asset(rel.target_id)
                if target is not None:
                    updated_common = target.common.model_copy(
                        update={"status": "superseded", "superseded_by": rel.source_id}
                    )
                    self.conn.execute(
                        "UPDATE assets SET status = 'superseded', common_json = ?, updated_at = ? "
                        "WHERE asset_id = ?",
                        (updated_common.model_dump_json(), utc_now_iso(), target.asset_id),
                    )
                source = self.get_asset(rel.source_id)
                if source is not None and source.common.supersedes != rel.target_id:
                    updated_src = source.common.model_copy(update={"supersedes": rel.target_id})
                    self.conn.execute(
                        "UPDATE assets SET common_json = ?, updated_at = ? WHERE asset_id = ?",
                        (updated_src.model_dump_json(), utc_now_iso(), source.asset_id),
                    )
            elif rel.relationship == "VARIANT_OF":
                source = self.get_asset(rel.source_id)
                if source is not None and source.common.variant_of != rel.target_id:
                    updated_src = source.common.model_copy(update={"variant_of": rel.target_id})
                    self.conn.execute(
                        "UPDATE assets SET common_json = ?, updated_at = ? WHERE asset_id = ?",
                        (updated_src.model_dump_json(), utc_now_iso(), source.asset_id),
                    )

    def upsert_embedding(self, *, asset_id: str, model_id: str, vector: list[float]) -> None:
        with self.conn:
            VectorIndex.upsert(self.conn, asset_id=asset_id, model_id=model_id, vector=vector)

    def search_fts(
        self, query: str, *, allowed_ids: set[str], top_k: int = 25
    ) -> list[tuple[str, float]]:
        return FTSIndex.search(self.conn, query, allowed_ids=allowed_ids, top_k=top_k)

    def search_vectors(
        self,
        query_vector: list[float],
        *,
        expected_model_id: str | None = None,
        allowed_ids: set[str],
        top_k: int = 25,
    ) -> list[tuple[str, float]]:
        return VectorIndex.search(
            self.conn,
            query_vector,
            expected_model_id=expected_model_id,
            allowed_ids=allowed_ids,
            top_k=top_k,
        )

    def stored_embedding_models(self) -> dict[tuple[str, int], int]:
        return VectorIndex.stored_model_counts(self.conn)

    def list_edges_for_asset(self, asset_id: str) -> list[AssetRelationship]:
        return LineageStore.list_edges_for_asset(self.conn, asset_id)

    def list_all_edges(self) -> list[AssetRelationship]:
        return LineageStore.list_all_edges(self.conn)

    def get_variant_cluster_ids(self, asset_id: str) -> set[str]:
        return LineageStore.get_variant_cluster_ids(self.conn, asset_id)

    def record_trace_step(self, step: AgentTraceStep) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO traces (
                    step_id, trace_id, flow, subject, step_name, tool_or_model,
                    latency_ms, prompt_tokens, completion_tokens, actual_cost_usd,
                    estimated_equivalent_cost_usd, status, fallback_from, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    step.step_id,
                    step.trace_id,
                    step.flow,
                    step.subject,
                    step.step_name,
                    step.tool_or_model,
                    step.latency_ms,
                    step.prompt_tokens,
                    step.completion_tokens,
                    step.actual_cost_usd,
                    step.estimated_equivalent_cost_usd,
                    step.status,
                    step.fallback_from,
                    json.dumps(step.details),
                    step.created_at,
                ),
            )

    def list_traces(self, *, limit: int = 200, flow: str | None = None) -> list[AgentTraceStep]:
        if flow:
            rows = self.conn.execute(
                "SELECT * FROM traces WHERE flow = ? ORDER BY created_at DESC LIMIT ?",
                (flow, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM traces ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            AgentTraceStep(
                step_id=str(r["step_id"]),
                trace_id=str(r["trace_id"]),
                flow=r["flow"],
                subject=str(r["subject"]),
                step_name=str(r["step_name"]),
                tool_or_model=str(r["tool_or_model"]),
                latency_ms=float(r["latency_ms"]),
                prompt_tokens=int(r["prompt_tokens"]),
                completion_tokens=int(r["completion_tokens"]),
                actual_cost_usd=float(r["actual_cost_usd"]),
                estimated_equivalent_cost_usd=float(r["estimated_equivalent_cost_usd"]),
                status=r["status"],
                fallback_from=r["fallback_from"],
                details=json.loads(r["details_json"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def record_content_gap(self, gap: ContentGapRecord) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO content_gaps (
                    gap_id, query, user_id, decomposed_filters_json, top_score, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    gap.gap_id,
                    gap.query,
                    gap.user_id,
                    json.dumps(gap.decomposed_filters),
                    gap.top_score,
                    gap.created_at,
                ),
            )

    def list_content_gaps(self, *, limit: int = 100) -> list[ContentGapRecord]:
        rows = self.conn.execute(
            "SELECT * FROM content_gaps ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            ContentGapRecord(
                gap_id=str(r["gap_id"]),
                query=str(r["query"]),
                user_id=str(r["user_id"]),
                decomposed_filters=json.loads(r["decomposed_filters_json"]),
                top_score=float(r["top_score"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def list_review_edits(self, *, asset_id: str | None = None) -> list[HumanReviewEdit]:
        if asset_id:
            rows = self.conn.execute(
                "SELECT * FROM review_edits WHERE asset_id = ? ORDER BY edited_at DESC",
                (asset_id,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM review_edits ORDER BY edited_at DESC"
            ).fetchall()
        return [
            HumanReviewEdit(
                edit_id=str(r["edit_id"]),
                asset_id=str(r["asset_id"]),
                field_path=str(r["field_path"]),
                old_value=json.loads(r["old_value_json"]) if r["old_value_json"] else None,
                new_value=json.loads(r["new_value_json"]) if r["new_value_json"] else None,
                editor=str(r["editor"]),
                edited_at=str(r["edited_at"]),
            )
            for r in rows
        ]

    @staticmethod
    def _row_to_asset(row: sqlite3.Row) -> AssetRecord:
        return AssetRecord(
            asset_id=str(row["asset_id"]),
            common=CommonMetadata.model_validate_json(row["common_json"]),
            business_context=BusinessContext.model_validate_json(row["business_context_json"]),
            asset_specific=json.loads(row["asset_specific_json"]),
            review_status=row["review_status"],
            content_hash=str(row["content_hash"]),
            compact_summary=str(row["compact_summary"]),
            approved_by=row["approved_by"],
            approved_at=row["approved_at"],
        )

    @staticmethod
    def _row_to_draft(row: sqlite3.Row) -> IngestionDraft:
        raw_annotations: dict[str, Any] = json.loads(row["field_annotations_json"])
        raw_candidates: list[dict[str, Any]] = json.loads(row["candidate_relationships_json"])
        return IngestionDraft(
            asset_id=str(row["asset_id"]),
            common=CommonMetadata.model_validate_json(row["common_json"]),
            business_context=BusinessContext.model_validate_json(row["business_context_json"]),
            asset_specific=json.loads(row["asset_specific_json"]),
            field_annotations={
                k: FieldAnnotation.model_validate(v) for k, v in raw_annotations.items()
            },
            candidate_relationships=[
                CandidateRelationship.model_validate(item) for item in raw_candidates
            ],
            compact_summary=str(row["compact_summary"]),
            content_hash=str(row["content_hash"]),
            review_status=row["review_status"],
            trace_id=str(row["trace_id"]),
            created_at=str(row["created_at"]),
        )
