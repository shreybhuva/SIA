"""Tests for Discovery Copilot: RBAC zero-leak, decomposition, dedup, variety, and no-match."""

from __future__ import annotations

import json
from pathlib import Path

from sia.config import get_settings
from sia.discovery import DiscoveryService, load_users
from sia.ingestion.service import build_embedding_text
from sia.llm.factory import (
    DeterministicHashEmbedAdapter,
    LocalFallbackRerankAdapter,
    MockChatAdapter,
)
from sia.observability.tracer import TraceRecorder
from sia.schemas import (
    AssetRelationship,
    BusinessContext,
    CommonMetadata,
    IngestionDraft,
)
from sia.store import AssetStore

ROOT = Path(__file__).resolve().parents[1]
USERS_CSV = ROOT / "SIA_Starter_Pack" / "reference" / "users.csv"


def _seed_asset(
    store: AssetStore,
    embedder: DeterministicHashEmbedAdapter,
    *,
    asset_id: str,
    title: str,
    asset_type: str = "deck",
    asset_purpose: str = "Pitch",
    er_number: str | None = "ER-2041",
    region: str = "EMEA",
    industry: list[str] | None = None,
    solution_area: list[str] | None = None,
    persona: list[str] | None = None,
    technology: list[str] | None = None,
    access_level: str = "internal",
    allowed_groups: list[str] | None = None,
    status: str = "current",
    summary: str = "",
    relationships: list[AssetRelationship] | None = None,
    approve: bool = True,
) -> None:
    draft = IngestionDraft(
        asset_id=asset_id,
        common=CommonMetadata(
            asset_id=asset_id,
            er_number=er_number,
            title=title,
            asset_type=asset_type,  # type: ignore[arg-type]
            file_name=f"{asset_id}.{asset_type}",
            location=f"drives/{region}/{asset_id}",
            region=region,
            access_level=access_level,  # type: ignore[arg-type]
            allowed_groups=allowed_groups or [],
            status=status,  # type: ignore[arg-type]
        ),
        business_context=BusinessContext(
            industry=industry or ["Manufacturing > Automotive > Connected Vehicles"],
            solution_area=solution_area or ["Predictive Maintenance"],
            persona=persona or ["CIO"],
            asset_purpose=asset_purpose,
            customer="Confidential",
            business_problem=summary or title,
            technology=technology or ["Python", "Kafka"],
        ),
        compact_summary=summary or title,
        content_hash=f"h-{asset_id}",
    )
    if not approve:
        store.save_draft(draft)
        return

    vec, _ = embedder.embed([build_embedding_text(draft)])
    store.commit_approval(
        draft,
        editor="U06",
        edits=[],
        relationships=relationships or [],
        embedding=(embedder.model_id, vec[0]),
    )


def _build_discovery(
    tmp_path: Path, responses: list[str]
) -> tuple[AssetStore, DeterministicHashEmbedAdapter, DiscoveryService]:
    store = AssetStore(tmp_path / "sia.db")
    embedder = DeterministicHashEmbedAdapter(dims=64)
    settings = get_settings(
        llm_provider="mock",
        reference_users_path=USERS_CSV,
        no_match_threshold=0.45,
    )
    tracer = TraceRecorder(sink=store.record_trace_step)
    svc = DiscoveryService(
        settings=settings,
        store=store,
        chat_port=MockChatAdapter(responses=responses),
        embed_port=embedder,
        rerank_port=LocalFallbackRerankAdapter(),
        tracer=tracer,
    )
    return store, embedder, svc


def test_rbac_blocks_confidential_assets_drafts_and_lineage_leaks(tmp_path: Path) -> None:
    users = load_users(USERS_CSV)
    assert "U03" in users and "U05" in users

    decomp_json = json.dumps(
        {
            "semantic_intent": "KYC onboarding document AI for a bank",
            "lexical_terms": ["KYC", "onboarding", "document", "bank"],
            "industry": ["Financial Services > Banking"],
            "solution_area": ["Document Intelligence"],
        }
    )
    store, embedder, svc = _build_discovery(tmp_path, [decomp_json, decomp_json])

    # Internal banking deck linked to confidential KYC case study.
    _seed_asset(
        store,
        embedder,
        asset_id="A-INT",
        title="Banking Onboarding Overview",
        er_number="ER-2210",
        region="APAC",
        industry=["Financial Services > Banking > Retail Banking"],
        solution_area=["Document Intelligence"],
        access_level="internal",
        summary="Internal overview of bank onboarding workflows.",
    )
    _seed_asset(
        store,
        embedder,
        asset_id="A-CONF",
        title="Meridian Federal Bank KYC — CONFIDENTIAL",
        asset_type="pdf",
        asset_purpose="Case study",
        er_number="ER-2210",
        region="APAC",
        industry=["Financial Services > Banking > Retail Banking"],
        solution_area=["Document Intelligence"],
        access_level="client_confidential",
        allowed_groups=["deal-team-ER-2210"],
        summary="Confidential KYC onboarding document AI for Meridian Federal Bank.",
        relationships=[
            AssetRelationship(source_id="A-CONF", relationship="CASE_STUDY_OF", target_id="A-INT")
        ],
    )
    _seed_asset(
        store,
        embedder,
        asset_id="A-DRAFT",
        title="Unapproved Bank KYC Draft",
        er_number="ER-2210",
        region="APAC",
        industry=["Financial Services > Banking"],
        solution_area=["Document Intelligence"],
        access_level="public",
        approve=False,
    )

    # U03 (not in deal-team-ER-2210) MUST NOT see A-CONF anywhere (not even in A-INT lineage!)
    resp_u03 = svc.query("KYC onboarding document AI for a bank", user="U03")
    returned_u03 = {card.asset.asset_id for card in resp_u03.results}
    assert "A-CONF" not in returned_u03
    assert "A-DRAFT" not in returned_u03
    for card in resp_u03.results:
        assert all(rel.asset_id != "A-CONF" for rel in card.related_assets)

    # U05 (member of deal-team-ER-2210) CAN see A-CONF, still not A-DRAFT.
    resp_u05 = svc.query("KYC onboarding document AI for a bank", user="U05")
    returned_u05 = {card.asset.asset_id for card in resp_u05.results}
    assert "A-CONF" in returned_u05
    assert "A-DRAFT" not in returned_u05
    store.close()


def test_flow_c_lineage_expansion_variant_collapse_and_region_preference(tmp_path: Path) -> None:
    q_emea = json.dumps(
        {
            "semantic_intent": "predictive maintenance for connected vehicles",
            "lexical_terms": ["predictive", "maintenance", "car", "vehicles"],
            "industry": ["Manufacturing > Automotive"],
            "solution_area": ["Predictive Maintenance"],
            "persona": ["CIO"],
            "region": ["EMEA"],
        }
    )
    q_amer = json.dumps(
        {
            "semantic_intent": "connected car data platform pitch",
            "lexical_terms": ["connected", "car", "platform", "pitch"],
            "industry": ["Manufacturing > Automotive > Connected Vehicles"],
            "asset_purpose": ["Pitch"],
        }
    )
    q_er = json.dumps(
        {
            "semantic_intent": "Everything related to ER-2041",
            "lexical_terms": ["ER-2041"],
            "er_number": "ER-2041",
            "include_variants_and_archived": True,
        }
    )
    q_case_only = json.dumps(
        {
            "semantic_intent": "predictive maintenance case studies",
            "lexical_terms": ["predictive", "maintenance", "case"],
            "asset_purpose": ["Case study"],
            "strict_purpose_only": True,
        }
    )

    store, embedder, svc = _build_discovery(tmp_path, [q_emea, q_amer, q_er, q_case_only])

    _seed_asset(
        store,
        embedder,
        asset_id="A-MASTER",
        title="Connected Vehicle Telematics — Pitch Deck",
        region="EMEA",
        persona=["CIO", "Head of Operations"],
        summary="Connected vehicle predictive maintenance telemetry pitch for European OEM.",
    )
    _seed_asset(
        store,
        embedder,
        asset_id="A-AMER",
        title="Connected Vehicle Telematics — AMER Edition",
        region="AMER",
        persona=["CIO", "Head of Operations"],
        summary="Connected vehicle predictive maintenance telemetry pitch for US OEM.",
        relationships=[
            AssetRelationship(source_id="A-AMER", relationship="VARIANT_OF", target_id="A-MASTER")
        ],
    )
    _seed_asset(
        store,
        embedder,
        asset_id="A-OLD",
        title="Connected Vehicle Analytics v1",
        region="EMEA",
        status="superseded",
        summary="Early connected vehicle analytics pitch v1.",
        relationships=[
            AssetRelationship(source_id="A-MASTER", relationship="SUPERSEDES", target_id="A-OLD")
        ],
    )
    _seed_asset(
        store,
        embedder,
        asset_id="A-CS",
        title="Case Study: Predictive Maintenance for European Car Maker",
        asset_type="pdf",
        asset_purpose="Case study",
        region="EMEA",
        summary="23% fewer roadside breakdowns via connected vehicle predictive maintenance.",
        relationships=[
            AssetRelationship(source_id="A-CS", relationship="CASE_STUDY_OF", target_id="A-MASTER")
        ],
    )
    _seed_asset(
        store,
        embedder,
        asset_id="A-REPO",
        title="telematics-pdm-accelerator",
        asset_type="repo",
        asset_purpose="Accelerator",
        region="EMEA",
        persona=["CTO", "Head of Data Science"],
        technology=["Python", "FastAPI", "React", "Kafka"],
        summary="Kafka and FastAPI anomaly detection accelerator for vehicle telemetry.",
        relationships=[
            AssetRelationship(source_id="A-REPO", relationship="IMPLEMENTS", target_id="A-MASTER")
        ],
    )

    # 1. EMEA U02: superseded excluded, AMER variant collapsed into EMEA winner, repo + PDF kept.
    resp_emea = svc.query(
        "I'm meeting the CIO of a European car maker next week about predictive maintenance.",
        user="U02",
        top_k=5,
    )
    ids_emea = [c.asset.asset_id for c in resp_emea.results]
    assert "A-OLD" not in ids_emea
    assert "A-MASTER" in ids_emea
    assert "A-AMER" not in ids_emea  # collapsed into A-MASTER
    assert "A-CS" in ids_emea
    assert "A-REPO" in ids_emea
    master_card = next(c for c in resp_emea.results if c.asset.asset_id == "A-MASTER")
    assert any(v.asset_id == "A-AMER" for v in master_card.collapsed_variants)
    assert any(r.asset_id == "A-REPO" for r in master_card.related_assets)

    # 2. AMER user U01: prefers A-AMER regional variant over A-MASTER!
    resp_amer = svc.query("Connected car data platform pitch", user="U01", top_k=5)
    ids_amer = [c.asset.asset_id for c in resp_amer.results]
    assert "A-AMER" in ids_amer
    assert "A-MASTER" not in ids_amer

    # 3. Explicit ER-2041 query returns ALL engagement assets including variants & superseded.
    resp_er = svc.query("Everything related to ER-2041", user="U02", top_k=5)
    ids_er = {c.asset.asset_id for c in resp_er.results}
    assert ids_er == {"A-MASTER", "A-AMER", "A-OLD", "A-CS", "A-REPO"}

    # 4. Hard purpose filter ("Case studies only") returns only Case study assets.
    resp_cs = svc.query("Case studies only: predictive maintenance", user="U02", top_k=5)
    assert [c.asset.asset_id for c in resp_cs.results] == ["A-CS"]
    store.close()


def test_flow_d_no_match_logs_content_gap_and_labels_partial_matches(tmp_path: Path) -> None:
    q_nomatch = json.dumps(
        {
            "semantic_intent": "public sector tax fraud detection",
            "lexical_terms": ["public", "sector", "tax", "fraud", "detection"],
            "industry": ["Public Sector > Tax & Revenue"],
            "solution_area": ["Fraud Detection"],
        }
    )
    store, embedder, svc = _build_discovery(tmp_path, [q_nomatch])

    _seed_asset(
        store,
        embedder,
        asset_id="A-INS",
        title="Solution Brief: AI for Insurance Claims",
        asset_type="pdf",
        asset_purpose="Solution brief",
        er_number=None,
        region="Global",
        industry=["Financial Services > Insurance"],
        solution_area=["Agentic Workflows", "Fraud Detection"],
        access_level="public",
        summary="Claims triage and fraud flagging for P&C insurance carriers.",
    )

    resp = svc.query("Public sector tax fraud detection", user="U01", top_k=5)
    assert resp.no_match is True
    assert "content gap" in resp.message.lower()
    assert all(card.match_tier == "partial" for card in resp.results)

    gaps = store.list_content_gaps()
    assert len(gaps) == 1
    assert gaps[0].query == "Public sector tax fraud detection"
    assert gaps[0].user_id == "U01"
    store.close()


def test_decomposer_keeps_purpose_soft_unless_explicitly_restricted(tmp_path: Path) -> None:
    from sia.discovery.decomposer import decompose_query

    settings = get_settings(llm_provider="mock")
    llm_over_strict = json.dumps(
        {
            "semantic_intent": "connected car data platform pitch",
            "lexical_terms": ["connected", "car", "pitch"],
            "industry": ["Manufacturing > Automotive > Connected Vehicles"],
            "asset_purpose": ["Pitch"],
            "strict_purpose_only": True,
        }
    )
    llm_explicit_only = json.dumps(
        {
            "semantic_intent": "insurance claims case studies",
            "lexical_terms": ["insurance", "claims"],
            "asset_purpose": ["Case study"],
            "strict_purpose_only": True,
        }
    )
    chat = MockChatAdapter(responses=[llm_over_strict, llm_explicit_only])

    soft_res = decompose_query(
        "Connected car data platform pitch for an OEM",
        chat_port=chat,
        settings=settings,
    )
    assert soft_res.hard_filters.asset_purpose == []
    assert soft_res.soft_filters.asset_purpose == ["Pitch"]

    hard_res = decompose_query(
        "Case studies only: anything on insurance claims",
        chat_port=chat,
        settings=settings,
    )
    assert hard_res.hard_filters.asset_purpose == ["Case study"]
    assert hard_res.soft_filters.asset_purpose == []
