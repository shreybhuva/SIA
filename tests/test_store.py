"""Tests for SQLite AssetStore, FTS5 search, VectorIndex, LineageStore, and telemetry."""

from __future__ import annotations

from pathlib import Path

import pytest

from sia.llm.factory import DeterministicHashEmbedAdapter
from sia.observability.tracer import TraceRecorder
from sia.schemas import (
    AssetRelationship,
    BusinessContext,
    CommonMetadata,
    ContentGapRecord,
    HumanReviewEdit,
    IngestionDraft,
)
from sia.store import AssetStore, EmbeddingDimensionMismatchError, sanitize_fts_query


def _make_draft(
    asset_id: str,
    *,
    er_number: str | None = "ER-2041",
    title: str = "Connected Vehicle Deck",
    location: str | None = None,
    status: str = "current",
) -> IngestionDraft:
    return IngestionDraft(
        asset_id=asset_id,
        common=CommonMetadata(
            asset_id=asset_id,
            er_number=er_number,
            title=title,
            asset_type="deck",
            file_name=f"{asset_id}.pptx",
            location=location or f"drives/EMEA/{asset_id}.pptx",
            status=status,  # type: ignore[arg-type]
        ),
        business_context=BusinessContext(
            industry=["Manufacturing > Automotive > Connected Vehicles"],
            solution_area=["Predictive Maintenance"],
            persona=["CIO"],
            asset_purpose="Pitch",
            customer="Confidential",
            business_problem="Siloed telemetry",
        ),
        asset_specific={"slide_count": 9},
        compact_summary=f"{title} telemetry predictive maintenance {er_number or ''}",
        content_hash=f"hash-{asset_id}",
    )


def test_draft_isolation_commit_fts_vector_and_supersedes(tmp_path: Path) -> None:
    store = AssetStore(tmp_path / "sia.db")
    embedder = DeterministicHashEmbedAdapter(dims=32)

    old_draft = _make_draft("SIA-0001", title="Old Telematics v1", status="current")
    store.save_draft(old_draft)

    # Drafts must stay invisible to approved queries and FTS5.
    assert store.list_assets(review_status="APPROVED") == []
    assert len(store.list_pending_drafts()) == 1
    assert store.search_fts("ER-2041", allowed_ids={"SIA-0001"}) == []

    v1_vec, _ = embedder.embed([old_draft.compact_summary])
    store.commit_approval(
        old_draft,
        editor="U06",
        edits=[],
        relationships=[],
        embedding=(embedder.model_id, v1_vec[0]),
    )

    new_draft = _make_draft("SIA-0002", title="Connected Vehicle Telematics v3")
    v3_vec, _ = embedder.embed([new_draft.compact_summary])
    store.commit_approval(
        new_draft,
        editor="U06",
        edits=[
            HumanReviewEdit(
                edit_id="ed-1",
                asset_id="SIA-0002",
                field_path="business_context.persona",
                old_value=["CIO"],
                new_value=["CIO", "Head of Operations"],
                editor="U06",
            )
        ],
        relationships=[
            AssetRelationship(
                source_id="SIA-0002",
                relationship="SUPERSEDES",
                target_id="SIA-0001",
                confidence=0.95,
                rationale="Newer final v3 supersedes v1",
            )
        ],
        embedding=(embedder.model_id, v3_vec[0]),
    )

    # Verify SUPERSEDES updated SIA-0001 lifecycle status.
    old_record = store.get_asset("SIA-0001")
    assert old_record is not None
    assert old_record.common.status == "superseded"
    assert old_record.common.superseded_by == "SIA-0002"

    # Verify sanitized FTS5 handles hyphenated ER-2041 & respects allowed_ids.
    assert '"ER-2041"' in sanitize_fts_query("Everything on ER-2041?")
    fts_hits = store.search_fts("ER-2041", allowed_ids={"SIA-0002"})
    assert [aid for aid, _ in fts_hits] == ["SIA-0002"]

    # Verify vector search respects allowed_ids.
    q_vec, _ = embedder.embed(["connected vehicle predictive maintenance"])
    vec_hits = store.search_vectors(
        q_vec[0], expected_model_id=embedder.model_id, allowed_ids={"SIA-0001", "SIA-0002"}
    )
    assert len(vec_hits) == 2

    # Verify embedding dimension/model mismatch raises explicit error.
    other_embedder = DeterministicHashEmbedAdapter(dims=64, model_name="other-embed")
    q_other, _ = other_embedder.embed(["query"])
    with pytest.raises(EmbeddingDimensionMismatchError):
        store.search_vectors(
            q_other[0],
            expected_model_id=other_embedder.model_id,
            allowed_ids={"SIA-0002"},
        )

    assert len(store.list_review_edits(asset_id="SIA-0002")) == 1
    store.close()


def test_variant_cluster_traces_and_gaps(tmp_path: Path) -> None:
    store = AssetStore(tmp_path / "sia.db")
    for aid in ("A1", "A2", "A3"):
        store.commit_approval(
            _make_draft(aid, title=f"Deck {aid}"),
            editor="U06",
            edits=[],
            relationships=[],
        )
    store.commit_approval(
        _make_draft("A2"),
        editor="U06",
        edits=[],
        relationships=[
            AssetRelationship(source_id="A2", relationship="VARIANT_OF", target_id="A1"),
            AssetRelationship(source_id="A3", relationship="VARIANT_OF", target_id="A1"),
        ],
    )
    assert store.get_variant_cluster_ids("A2") == {"A1", "A2", "A3"}

    tracer = TraceRecorder(sink=store.record_trace_step)
    tid = tracer.new_trace_id("disc")
    with tracer.step(
        trace_id=tid, flow="discovery", subject="Q18", step_name="decompose", tool_or_model="m:free"
    ):
        pass
    assert len(store.list_traces(flow="discovery")) == 1

    store.record_content_gap(
        ContentGapRecord(
            gap_id="gap-1",
            query="Public sector tax fraud",
            user_id="U01",
            decomposed_filters={"industry": ["Public Sector"]},
            top_score=0.12,
        )
    )
    gaps = store.list_content_gaps()
    assert len(gaps) == 1
    assert gaps[0].query == "Public sector tax fraud"
    store.close()
