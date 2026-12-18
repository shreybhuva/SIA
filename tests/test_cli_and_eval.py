"""Tests for CLI commands, offline evaluator across 46 gold assets / 25 queries, and UI syntax."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

from sia.cli import main as cli_main
from sia.config import get_settings
from sia.discovery import DiscoveryService
from sia.eval import evaluate_catalog_and_queries
from sia.ingestion.service import build_embedding_text
from sia.llm.factory import (
    DeterministicHashEmbedAdapter,
    LocalFallbackRerankAdapter,
    MockChatAdapter,
)
from sia.schemas import AssetRelationship, BusinessContext, CommonMetadata, IngestionDraft
from sia.store import AssetStore

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "SIA_Starter_Pack" / "corpus"
GOLD = ROOT / "SIA_Starter_Pack" / "gold"
USERS_CSV = ROOT / "SIA_Starter_Pack" / "reference" / "users.csv"


def test_cli_ingest_review_query_batch_and_reindex(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "cli.db"
    deck = (
        CORPUS
        / "drives/EMEA/Sales Enablement/Industries/Manufacturing/Automotive/Pursuits/2025"
        / "ER-2041 Telematics/Final/Connected Vehicle Telematics - Pitch Deck v3.pptx"
    )
    rc = cli_main(
        [
            "ingest",
            str(deck),
            "--er",
            "ER-2041",
            "--provider",
            "mock",
            "--db",
            str(db_path),
            "--json",
        ]
    )
    assert rc == 0
    draft_out = json.loads(capsys.readouterr().out)
    asset_id = draft_out["asset_id"]
    assert draft_out["review_status"] == "PENDING_REVIEW"

    assert cli_main(["review", "--list", "--provider", "mock", "--db", str(db_path)]) == 0
    assert asset_id in capsys.readouterr().out

    assert (
        cli_main(["review", "--approve", asset_id, "--provider", "mock", "--db", str(db_path)]) == 0
    )
    assert f"Approved {asset_id}" in capsys.readouterr().out

    queries_file = tmp_path / "batch_queries.json"
    queries_file.write_text(
        json.dumps([{"query": "Connected Vehicle Telematics", "user_id": "U02"}]),
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                "query",
                "--queries-file",
                str(queries_file),
                "--provider",
                "mock",
                "--db",
                str(db_path),
                "--json",
            ]
        )
        == 0
    )
    q_out = json.loads(capsys.readouterr().out)
    assert len(q_out) == 1
    assert q_out[0]["results"][0]["asset"]["asset_id"] == asset_id

    assert cli_main(["reindex-embeddings", "--provider", "mock", "--db", str(db_path)]) == 0
    assert "Re-embedded 1" in capsys.readouterr().out


def test_evaluator_on_46_asset_catalog_and_25_queries(tmp_path: Path) -> None:
    store = AssetStore(tmp_path / "eval.db")
    embedder = DeterministicHashEmbedAdapter(dims=128)
    settings = get_settings(
        llm_provider="mock",
        reference_users_path=USERS_CSV,
        no_match_threshold=0.35,
    )

    # Load all 46 gold records into store to benchmark Retrieval, Variety, Dedup, Lineage, and RBAC.
    for meta_file in sorted((GOLD / "metadata").glob("*.json")):
        raw = json.loads(meta_file.read_text(encoding="utf-8"))
        common = CommonMetadata.model_validate(raw["common"])
        business = BusinessContext.model_validate(raw["business_context"])
        summary = (
            f"{common.title}. {business.business_problem} "
            f"{' '.join(business.outcomes)} {' '.join(business.technology)}"
        )
        draft = IngestionDraft(
            asset_id=common.asset_id,
            common=common,
            business_context=business,
            asset_specific=raw["asset_specific"],
            compact_summary=summary,
            content_hash=f"hash-{common.asset_id}",
        )
        vec, _ = embedder.embed([build_embedding_text(draft)])
        store.commit_approval(
            draft,
            editor="U06",
            edits=[],
            relationships=[],
            embedding=(embedder.model_id, vec[0]),
        )

    with (GOLD / "relationships.csv").open("r", encoding="utf-8", newline="") as fh:
        edges = [
            AssetRelationship(
                source_id=row["source"].strip(),
                relationship=row["relationship"].strip(),  # type: ignore[arg-type]
                target_id=row["target"].strip(),
            )
            for row in csv.DictReader(fh)
        ]
    # Attach all relationships through commit on first asset cleanly.
    from sia.store.lineage_store import LineageStore

    with store.conn:
        LineageStore.upsert(store.conn, edges)

    # Feed expected_filters as mock decomposer responses to isolate retrieval & rerank quality.
    queries_raw = json.loads((GOLD / "queries.json").read_text(encoding="utf-8"))
    decomp_responses: list[str] = []
    for q in queries_raw:
        ef = q.get("expected_filters", {})
        low_q = q["query"].lower()
        decomp_responses.append(
            json.dumps(
                {
                    "semantic_intent": q["query"],
                    "lexical_terms": [w for w in q["query"].split() if len(w) > 2],
                    "industry": ef.get("industry", []),
                    "solution_area": ef.get("solution_area", []),
                    "persona": ef.get("persona", []),
                    "region": ef.get("region", []),
                    "asset_purpose": ef.get("asset_purpose", []),
                    "technology": ef.get("technology", []),
                    "er_number": ef.get("er_number"),
                    "strict_purpose_only": "only" in low_q
                    or low_q.startswith("what code accelerators"),
                    "include_variants_and_archived": bool(ef.get("er_number")),
                }
            )
        )

    discovery = DiscoveryService(
        settings=settings,
        store=store,
        chat_port=MockChatAdapter(responses=decomp_responses),
        embed_port=embedder,
        rerank_port=LocalFallbackRerankAdapter(),
    )
    report = evaluate_catalog_and_queries(store=store, discovery=discovery, gold_dir=GOLD)

    assert report.tagging.matched_assets == 46
    assert report.tagging.estimated_field_edit_rate == 0.0
    assert report.lineage.recall == 1.0
    assert report.retrieval.total_permission_leaks == 0
    assert report.retrieval.queries_with_variant_duplicates == 0
    assert report.retrieval.no_match_accuracy == 1.0
    assert report.retrieval.mean_recall_at_5 >= 0.85
    assert report.retrieval.mean_ndcg_at_5 >= 0.80
    store.close()


def test_streamlit_ui_files_parse_cleanly() -> None:
    ui_dir = ROOT / "src" / "sia" / "ui"
    py_files = list(ui_dir.rglob("*.py"))
    assert len(py_files) >= 3
    for py_file in py_files:
        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
