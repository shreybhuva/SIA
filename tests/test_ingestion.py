"""Tests for 3-tier crawler, subagents, Flow A/B review & lineage, and incremental skip."""

from __future__ import annotations

import json
from pathlib import Path

from sia.config import get_settings
from sia.ingestion import IngestionService, discover_assets
from sia.llm.factory import DeterministicHashEmbedAdapter, MockChatAdapter
from sia.llm.ports import ChatResponse, LLMUsage, ToolCallRequest
from sia.observability.tracer import TraceRecorder
from sia.store import AssetStore

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "SIA_Starter_Pack" / "corpus"


def test_three_tier_crawler_handles_starter_corpus_and_unknown_layouts(tmp_path: Path) -> None:
    # 1. On starter corpus: drives/ skips Tier 3; only repos/ triggers boundary resolution once.
    boundary_calls: list[str] = []

    def _mock_boundary(subtree_root: Path, tree_text: str) -> list[str]:
        boundary_calls.append(subtree_root.name)
        assert "telematics-pdm-accelerator" in tree_text
        return ["telematics-pdm-accelerator", "fs-mobile-app", "claims-triage-agent"]

    corpus_units = discover_assets(CORPUS, resolve_repo_boundaries=_mock_boundary)
    assert len(boundary_calls) == 1
    assert boundary_calls[0] == "repos"
    assert len(corpus_units) == 46
    counts = {t: sum(1 for u in corpus_units if u.asset_type == t) for t in ("deck", "pdf", "repo")}
    assert counts == {"deck": 21, "pdf": 22, "repo": 3}

    # 2. On unknown mixed directory without a `repos/` folder:
    unknown = tmp_path / "held_out_drop"
    (unknown / "git_service" / ".git").mkdir(parents=True)
    (unknown / "git_service" / "app.py").write_text("print('hi')\n", encoding="utf-8")

    mono = unknown / "nested" / "custom_accelerator"
    (mono / "backend").mkdir(parents=True)
    (mono / "frontend").mkdir(parents=True)
    (mono / "docs").mkdir(parents=True)
    (mono / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    (mono / "backend" / "requirements.txt").write_text("fastapi\n", encoding="utf-8")
    (mono / "frontend" / "package.json").write_text("{}\n", encoding="utf-8")
    # PDF inside repo must NOT be double-ingested as a standalone asset.
    (mono / "docs" / "arch.pdf").write_bytes(b"%PDF-1.4\n")
    # Standalone deck next to nested folder MUST still be discovered.
    (unknown / "nested" / "pitch.pptx").write_bytes(b"fake-pptx")

    # Test heuristic fallback (resolve_repo_boundaries=None) on unknown folder.
    unknown_units = discover_assets(unknown)
    locs = {(u.asset_type, u.source_location) for u in unknown_units}
    assert ("repo", "git_service") in locs
    assert ("repo", "nested/custom_accelerator") in locs
    assert ("deck", "nested/pitch.pptx") in locs
    assert ("pdf", "nested/custom_accelerator/docs/arch.pdf") not in locs


def test_flow_a_and_flow_b_review_diffs_lineage_and_incremental_skip(tmp_path: Path) -> None:
    store = AssetStore(tmp_path / "sia.db")
    tracer = TraceRecorder(sink=store.record_trace_step)
    settings = get_settings(llm_provider="mock", db_path=tmp_path / "sia.db")
    embed = DeterministicHashEmbedAdapter(dims=64)

    deck_draft_json = json.dumps(
        {
            "er_number": "ER-2041",
            "title": "Connected Vehicle Telematics — Pitch Deck",
            "owner": "emea-presales@company.example",
            "region": "Europe",
            "access_level": "internal",
            "status": "current",
            "industry": ["Manufacturing"],
            "solution_area": ["Data Platforms", "Predictive Maintenance"],
            "persona": ["CIO"],
            "asset_purpose": "Pitch",
            "customer": "Confidential",
            "business_problem": "Telemetry landed in siloed regional stores.",
            "outcomes": ["23% fewer breakdowns"],
            "technology": ["Kafka", "FastAPI", "React"],
            "version": "v3",
            "compact_summary": (
                "Connected vehicle telematics predictive maintenance pitch and accelerator code."
            ),
            "field_confidence": {"business_context.industry": 0.65, "common.er_number": 0.96},
            "field_evidence": {"common.er_number": "Speaker note 1 mentions ER-2041"},
        }
    )

    repo_draft_json = json.dumps(
        {
            "er_number": "ER-2041",
            "title": "telematics-pdm-accelerator",
            "owner": "emea-presales@company.example",
            "region": "EMEA",
            "access_level": "internal",
            "status": "current",
            "industry": ["Manufacturing > Automotive > Connected Vehicles"],
            "solution_area": ["Predictive Maintenance", "IoT Analytics"],
            "persona": ["CTO", "Head of Data Science"],
            "asset_purpose": "Accelerator",
            "customer": "Confidential",
            "business_problem": "Vehicle telemetry anomaly scoring.",
            "outcomes": ["23% fewer roadside breakdowns"],
            "technology": ["Python", "FastAPI", "React", "Kafka", "PostgreSQL"],
            "frameworks": ["FastAPI", "React", "Vite"],
            "apis_called": ["Kafka topic vehicle.telemetry.v1"],
            "databases": ["TimescaleDB (PostgreSQL)"],
            "deployable": "Docker Compose",
            "compact_summary": "React dashboard and FastAPI Kafka anomaly ingestion accelerator.",
            "field_confidence": {"business_context.solution_area": 0.91},
            "field_evidence": {"business_context.solution_area": "README + ingestion/app.py"},
        }
    )

    chat = MockChatAdapter(
        responses=[
            # Flow A: 1 call for DeckSubagent
            deck_draft_json,
            # Flow B: CodeRepoSubagent calls read_repo_file first, then returns JSON
            ChatResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(
                        call_id="t1",
                        name="read_repo_file",
                        arguments={"relative_path": "ingestion/app.py"},
                    )
                ],
                usage=LLMUsage(prompt_tokens=100, completion_tokens=20, model_used="mock:free"),
            ),
            repo_draft_json,
        ]
    )

    svc = IngestionService(
        settings=settings,
        store=store,
        chat_port=chat,
        vision_port=chat,
        embed_port=embed,
        tracer=tracer,
    )

    # Flow A: ingest deck -> PENDING_REVIEW -> reviewer edits industry & persona -> approve
    deck_path = (
        CORPUS
        / "drives/EMEA/Sales Enablement/Industries/Manufacturing/Automotive/Pursuits/2025"
        / "ER-2041 Telematics/Final/Connected Vehicle Telematics - Pitch Deck v3.pptx"
    )
    deck_draft = svc.ingest_asset(
        deck_path,
        source_location="drives/EMEA/ER-2041/Connected Vehicle Telematics - Pitch Deck v3.pptx",
        er_number="ER-2041",
    )
    assert deck_draft is not None
    assert deck_draft.review_status == "PENDING_REVIEW"
    assert deck_draft.common.region == "EMEA"  # normalized from "Europe"
    assert deck_draft.asset_specific["slide_count"] == 9  # deterministic count preserved

    edited = deck_draft.model_copy(deep=True)
    edited.business_context.industry = ["Manufacturing > Automotive > Connected Vehicles"]
    edited.business_context.persona = ["CIO", "Head of Operations"]
    approved_deck = svc.approve_draft(deck_draft.asset_id, updated_draft=edited, editor="U06")
    assert approved_deck.review_status == "APPROVED"

    edits = store.list_review_edits(asset_id=approved_deck.asset_id)
    assert {e.field_path for e in edits} == {
        "business_context.industry",
        "business_context.persona",
    }

    # Flow B: ingest linked repo -> CodeRepoSubagent uses read_repo_file -> links to Flow A deck
    repo_draft = svc.ingest_asset(
        CORPUS / "repos/telematics-pdm-accelerator",
        source_location="https://github.example.com/accelerators/telematics-pdm-accelerator",
        related_to=approved_deck.asset_id,
    )
    assert repo_draft is not None
    assert repo_draft.asset_specific["file_count"] == 14
    assert repo_draft.asset_specific["lines_of_code"] == 310
    rel_types = {
        (r.source_id, r.relationship, r.target_id) for r in repo_draft.candidate_relationships
    }
    assert (repo_draft.asset_id, "IMPLEMENTS", approved_deck.asset_id) in rel_types
    assert (approved_deck.asset_id, "REFERENCES", repo_draft.asset_id) in rel_types

    approved_repo = svc.approve_draft(repo_draft.asset_id, updated_draft=repo_draft, editor="U06")
    edges = store.list_edges_for_asset(approved_repo.asset_id)
    assert any(
        e.relationship == "IMPLEMENTS" and e.target_id == approved_deck.asset_id for e in edges
    )

    # Incremental ingestion skip: re-ingesting unchanged approved deck makes 0 LLM calls.
    calls_before = len(chat.calls)
    res_skip = svc.ingest_asset(
        deck_path,
        source_location="drives/EMEA/ER-2041/Connected Vehicle Telematics - Pitch Deck v3.pptx",
    )
    assert res_skip is not None
    assert res_skip.asset_id == approved_deck.asset_id
    assert len(chat.calls) == calls_before
    assert any(t.step_name == "incremental_skip" for t in store.list_traces(flow="ingestion"))

    # Reindex embeddings works cleanly.
    assert svc.reindex_embeddings() == 2
    store.close()


def test_scanned_pdf_routes_to_vision_port_and_entity_lineage_without_er(tmp_path: Path) -> None:
    store = AssetStore(tmp_path / "sia.db")
    settings = get_settings(llm_provider="mock")
    embed = DeterministicHashEmbedAdapter(dims=64)

    text_chat = MockChatAdapter(
        responses=[
            json.dumps(
                {
                    "er_number": "ER-2150",
                    "title": "Field Service Technician App — Lumen Fiber",
                    "region": "AMER",
                    "industry": ["Telecom & Media > Broadband & Fiber"],
                    "solution_area": ["Field Service"],
                    "persona": ["CTO"],
                    "asset_purpose": "Pitch",
                    "customer": "Lumen Fiber Networks",
                    "business_problem": "Paper work orders.",
                    "compact_summary": "Lumen Fiber field service technician mobile app pitch.",
                }
            ),
            # fs-mobile-app inspects lib/services/api_client.dart, then emits draft WITHOUT ER#
            ChatResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(
                        call_id="tc1",
                        name="read_repo_file",
                        arguments={"relative_path": "lib/services/api_client.dart"},
                    )
                ],
            ),
            json.dumps(
                {
                    "er_number": None,
                    "title": "fs-mobile-app",
                    "region": "AMER",
                    "industry": ["Telecom & Media > Broadband & Fiber"],
                    "solution_area": ["Field Service", "Mobile Apps"],
                    "persona": ["CTO", "Head of Operations"],
                    "asset_purpose": "Accelerator",
                    "customer": "Lumen Fiber Networks",
                    "business_problem": "Offline technician dispatch mobile app.",
                    "technology": ["Flutter"],
                    "frameworks": ["Flutter", "sqflite"],
                    "apis_called": ["fieldops-api.lumenfiber.example/v2"],
                    "databases": ["SQLite on device"],
                    "deployable": "Flutter mobile build",
                    "compact_summary": (
                        "Flutter field service mobile app for Lumen Fiber technicians."
                    ),
                }
            ),
        ]
    )
    vision_chat = MockChatAdapter(
        responses=[
            json.dumps(
                {
                    "er_number": "ER-1720",
                    "title": "Case Study: Harvest Lane Grocers Cuts Fresh Waste by 31%",
                    "region": "AMER",
                    "industry": ["Retail & CPG > Grocery"],
                    "solution_area": ["Forecasting"],
                    "persona": ["Head of Supply Chain"],
                    "asset_purpose": "Case study",
                    "customer": "Harvest Lane Grocers",
                    "business_problem": "Fresh food waste at 9% of sales.",
                    "outcomes": ["Fresh waste down 31%"],
                    "technology": ["Python", "BigQuery"],
                    "compact_summary": "Harvest Lane Grocers demand forecasting case study.",
                }
            )
        ]
    )

    svc = IngestionService(
        settings=settings,
        store=store,
        chat_port=text_chat,
        vision_port=vision_chat,
        embed_port=embed,
    )

    # 1. Scanned PDF routes to vision_port with raw PDF attachment.
    scanned_pdf = CORPUS / "drives/AMER/Marketing/Case Studies/Retail/scanned/scan_0042.pdf"
    scan_draft = svc.ingest_asset(
        scanned_pdf,
        source_location="drives/AMER/Marketing/Case Studies/Retail/scanned/scan_0042.pdf",
    )
    assert scan_draft is not None
    assert len(vision_chat.calls) == 1
    assert vision_chat.calls[0][1].attachments[0].kind == "pdf"
    assert scan_draft.asset_specific["scanned"] is True

    # 2. Entity-overlap lineage catches Lumen Fiber repo <-> deck even without ER# in code.
    deck_path = (
        CORPUS
        / "drives/AMER/Shared/01_Pursuits/FY25/Telecom/Lumen Fiber/Pitch/Lumen field tech app.pptx"
    )
    lumen_deck = svc.ingest_asset(
        deck_path,
        source_location="drives/AMER/Lumen field tech app.pptx",
        auto_approve=True,
    )
    assert lumen_deck is not None

    repo_draft = svc.ingest_asset(
        CORPUS / "repos/fs-mobile-app",
        source_location="https://github.example.com/accelerators/fs-mobile-app",
    )
    assert repo_draft is not None
    assert any(
        r.relationship == "IMPLEMENTS" and r.target_id == lumen_deck.asset_id
        for r in repo_draft.candidate_relationships
    )
    store.close()


def test_lineage_precision_customer_stopwords_and_master_anchoring() -> None:
    from sia.ingestion.lineage import propose_relationships
    from sia.schemas import AssetRecord, BusinessContext, CommonMetadata, IngestionDraft

    def _rec(
        aid: str,
        *,
        title: str,
        loc: str,
        atype: str = "deck",
        purpose: str = "Pitch",
        er: str | None = None,
        region: str = "Global",
        cust: str | None = None,
        status: str = "current",
        summary: str = "",
        apis: list[str] | None = None,
    ) -> AssetRecord:
        return AssetRecord(
            asset_id=aid,
            common=CommonMetadata(
                asset_id=aid,
                er_number=er,
                title=title,
                asset_type=atype,  # type: ignore[arg-type]
                file_name=loc.split("/")[-1],
                location=loc,
                region=region,
                status=status,  # type: ignore[arg-type]
            ),
            business_context=BusinessContext(
                asset_purpose=purpose,
                customer=cust,
            ),
            asset_specific={"apis_called": apis or []},
            compact_summary=summary or title,
            review_status="APPROVED",
        )

    existing = [
        _rec(
            "A-MERIDIAN",
            title="Meridian Federal Bank KYC",
            loc="drives/APAC/Meridian.pptx",
            cust="Meridian Federal Bank",
        ),
        _rec(
            "A-LINDQVIST",
            title="Lindqvist Private Bank Copilot",
            loc="drives/EMEA/Lindqvist.pptx",
            cust="Lindqvist Private Bank",
        ),
        _rec(
            "A-BW-PITCH",
            title="Agentic Claims Triage — Brightwater Mutual",
            loc="drives/AMER/Brightwater.pptx",
            er="ER-2105",
            cust="Brightwater Mutual",
        ),
        _rec(
            "A-OUTLOOK-23",
            title="Manufacturing AI Outlook 2023",
            loc="drives/Global/archive/Outlook2023.pdf",
            atype="pdf",
            purpose="Point of view",
            status="superseded",
            summary="AI pilots in manufacturing plants.",
        ),
        _rec(
            "A-CV-AMER",
            title="Connected Vehicle Telematics — Pitch Deck (AMER edition)",
            loc="drives/AMER/Telematics_AMER_v2.pptx",
            er="ER-2041",
            region="AMER",
        ),
        _rec(
            "A-CV-MASTER",
            title="Connected Vehicle Telematics — Pitch Deck",
            loc="drives/EMEA/Final/Connected Vehicle Telematics v3.pptx",
            er="ER-2041",
            region="EMEA",
        ),
        _rec(
            "A-LUMEN-DECK",
            title="Field Service Technician App",
            loc="drives/AMER/Lumen.pptx",
            er="ER-2150",
            cust="Lumen Fiber Networks",
        ),
    ]

    # 1. Aurum Bank case study must NOT match Meridian or Lindqvist merely on "Bank".
    aurum_cs = IngestionDraft(
        asset_id="D-AURUM-CS",
        common=CommonMetadata(
            asset_id="D-AURUM-CS",
            er_number="ER-1950",
            title="Aurum Bank Doubles Cross-Sell",
            asset_type="pdf",
            file_name="Aurum_CS.pdf",
            location="drives/INDIA/Aurum_CS.pdf",
            region="India",
        ),
        business_context=BusinessContext(
            asset_purpose="Case study",
            customer="Aurum Bank",
        ),
        compact_summary="Aurum Bank cross-sell conversion.",
    )
    aurum_rels = propose_relationships(aurum_cs, existing)
    assert aurum_rels == []

    # 2. Brightwater workshop missing ER# still links PRECEDES -> Brightwater Pitch.
    bw_ws = IngestionDraft(
        asset_id="D-BW-WS",
        common=CommonMetadata(
            asset_id="D-BW-WS",
            er_number=None,
            title="Claims Transformation Discovery Workshop",
            asset_type="deck",
            file_name="final_v7_USE_THIS.pptx",
            location="drives/AMER/final_v7.pptx",
            region="AMER",
        ),
        business_context=BusinessContext(
            asset_purpose="Pitch",
            customer="Brightwater Mutual",
        ),
        compact_summary="Brightwater Mutual claims discovery workshop.",
    )
    bw_rels = propose_relationships(bw_ws, existing)
    assert any(
        r.source_id == "D-BW-WS" and r.relationship == "PRECEDES" and r.target_id == "A-BW-PITCH"
        for r in bw_rels
    )

    # 3. Outlook 2025 links SUPERSEDES -> Outlook 2023 via title stem even with fresh summary.
    outlook_25 = IngestionDraft(
        asset_id="D-OUTLOOK-25",
        common=CommonMetadata(
            asset_id="D-OUTLOOK-25",
            title="Manufacturing AI Outlook 2025",
            asset_type="pdf",
            file_name="Outlook2025.pdf",
            location="drives/Global/Outlook2025.pdf",
            region="Global",
        ),
        business_context=BusinessContext(asset_purpose="Point of view"),
        compact_summary="Agentic assistants on the factory shop floor.",
    )
    out_rels = propose_relationships(outlook_25, existing)
    assert any(
        r.source_id == "D-OUTLOOK-25"
        and r.relationship == "SUPERSEDES"
        and r.target_id == "A-OUTLOOK-23"
        for r in out_rels
    )

    # 4. ER-2041 Case study links ONLY to canonical master (A-CV-MASTER), NOT AMER edition.
    cv_cs = IngestionDraft(
        asset_id="D-CV-CS",
        common=CommonMetadata(
            asset_id="D-CV-CS",
            er_number="ER-2041",
            title="Case Study: Connected Vehicle PdM",
            asset_type="pdf",
            file_name="CS_CV.pdf",
            location="drives/EMEA/CS_CV.pdf",
            region="EMEA",
        ),
        business_context=BusinessContext(asset_purpose="Case study", customer="Confidential"),
        compact_summary="Connected vehicle predictive maintenance case study.",
    )
    cv_rels = propose_relationships(cv_cs, existing)
    targets = {r.target_id for r in cv_rels if r.relationship == "CASE_STUDY_OF"}
    assert targets == {"A-CV-MASTER"}

    # 5. Repo with customer="Confidential" links to Lumen Fiber via title/API token match.
    lumen_repo = IngestionDraft(
        asset_id="D-LUMEN-REPO",
        common=CommonMetadata(
            asset_id="D-LUMEN-REPO",
            title="Lumen Field Tech — Flutter Mobile App",
            asset_type="repo",
            file_name="fs-mobile-app",
            location="repos/fs-mobile-app",
            region="Global",
        ),
        business_context=BusinessContext(asset_purpose="Accelerator", customer="Confidential"),
        asset_specific={"apis_called": ["fieldops-api.lumenfiber.example/v2"]},
        compact_summary="Flutter broadband field technician mobile app.",
    )
    lumen_rels = propose_relationships(lumen_repo, existing)
    assert any(
        r.source_id == "D-LUMEN-REPO"
        and r.relationship == "IMPLEMENTS"
        and r.target_id == "A-LUMEN-DECK"
        for r in lumen_rels
    )
