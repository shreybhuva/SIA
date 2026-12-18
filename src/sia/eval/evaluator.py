"""Offline benchmark evaluator against `SIA_Starter_Pack/gold/`.

NOTE: This module is strictly for offline evaluation (`sia eval`). Runtime modules
(`extractors/`, `ingestion/`, `discovery/`, `store/`, `llm/`, `ui/`) never import it.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from sia.discovery.service import DiscoveryService
from sia.ingestion.taxonomy import normalize_asset_purpose, normalize_er_number, normalize_region
from sia.schemas import AssetRecord
from sia.store.db import AssetStore


class TaggingMetrics(BaseModel):
    """Accuracy and reviewer edit-rate metrics across matched gold assets."""

    matched_assets: int = 0
    total_gold_assets: int = 0
    industry_prefix_accuracy: float = 0.0
    solution_area_f1: float = 0.0
    persona_f1: float = 0.0
    asset_purpose_accuracy: float = 0.0
    er_number_accuracy: float = 0.0
    region_accuracy: float = 0.0
    access_level_accuracy: float = 0.0
    status_accuracy: float = 0.0
    estimated_field_edit_rate: float = 0.0


class LineageMetrics(BaseModel):
    """Precision and recall against `gold/relationships.csv`."""

    gold_edges: int = 0
    predicted_edges: int = 0
    true_positives: int = 0
    precision: float = 0.0
    recall: float = 0.0


class QueryEvalCase(BaseModel):
    """Per-query diagnostic result for error analysis."""

    query_id: str
    user_id: str
    query: str
    recall_at_5: float = 0.0
    ndcg_at_5: float = 0.0
    top5_distinct_types: int = 0
    top5_variant_duplicates: int = 0
    permission_leaks: list[str] = Field(default_factory=list)
    expected_no_match: bool = False
    predicted_no_match: bool = False
    returned_gold_ids: list[str] = Field(default_factory=list)


class RetrievalMetrics(BaseModel):
    """Aggregate discovery metrics across `gold/queries.json`."""

    total_queries: int = 0
    mean_recall_at_5: float = 0.0
    mean_ndcg_at_5: float = 0.0
    mean_top5_variety: float = 0.0
    queries_with_variant_duplicates: int = 0
    total_permission_leaks: int = 0
    no_match_accuracy: float = 0.0


class EvaluationReport(BaseModel):
    """Complete evaluation report uniting tagging, lineage, retrieval, and safety."""

    tagging: TaggingMetrics
    lineage: LineageMetrics
    retrieval: RetrievalMetrics
    per_query: list[QueryEvalCase] = Field(default_factory=list)


def _norm_set_f1(pred: list[str], gold: list[str]) -> float:
    p = {x.strip().lower() for x in pred if x.strip()}
    g = {x.strip().lower() for x in gold if x.strip()}
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    inter = len(p & g)
    return (2.0 * inter) / (len(p) + len(g))


def _industry_prefix_match(pred: list[str], gold: list[str]) -> float:
    if not gold:
        return 1.0 if not pred else 0.0
    if not pred:
        return 0.0
    for g in gold:
        g_parts = [s.strip().lower() for s in g.split(">") if s.strip()]
        for p in pred:
            p_parts = [s.strip().lower() for s in p.split(">") if s.strip()]
            if not g_parts or not p_parts:
                continue
            if p_parts == g_parts:
                return 1.0
            if len(g_parts) >= 2 and len(p_parts) >= 2 and p_parts[:2] == g_parts[:2]:
                return 0.85
            if p_parts[0] == g_parts[0]:
                return 0.5
    return 0.0


def _match_store_to_gold(
    store_assets: list[AssetRecord], gold_records: dict[str, dict[str, Any]]
) -> dict[str, str]:
    """Map `store_asset_id -> gold_asset_id` by location/local_path/filename (no gold leakage)."""
    by_loc: dict[str, str] = {}
    by_local: dict[str, str] = {}
    by_name: dict[str, str] = {}
    for gid, gdata in gold_records.items():
        gc = gdata["common"]
        by_loc[gc["location"]] = gid
        if gc.get("local_path"):
            by_local[gc["local_path"]] = gid
            by_local[gc["local_path"].removeprefix("corpus/")] = gid
        by_name[gc["file_name"]] = gid

    mapping: dict[str, str] = {}
    for asset in store_assets:
        loc = asset.common.location
        gid = by_loc.get(loc) or by_local.get(loc) or by_name.get(asset.common.file_name)
        if gid:
            mapping[asset.asset_id] = gid
    return mapping


def _dcg_at_k(grades: list[int], k: int = 5) -> float:
    total = 0.0
    for idx, rel in enumerate(grades[:k], start=1):
        if rel > 0:
            total += (2**rel - 1) / math.log2(idx + 1)
    return total


def evaluate_catalog_and_queries(
    *,
    store: AssetStore,
    discovery: DiscoveryService,
    gold_dir: Path,
) -> EvaluationReport:
    """Evaluate stored catalog metadata, relationships, and discovery responses against `gold/`."""
    gold_meta_dir = gold_dir / "metadata"
    gold_records: dict[str, dict[str, Any]] = {}
    for meta_file in sorted(gold_meta_dir.glob("*.json")):
        payload = json.loads(meta_file.read_text(encoding="utf-8"))
        gold_records[payload["asset_id"]] = payload

    approved_assets = store.list_assets(review_status="APPROVED")
    store_to_gold = _match_store_to_gold(approved_assets, gold_records)
    gold_to_store = {v: k for k, v in store_to_gold.items()}

    # 1. Tagging accuracy & simulated reviewer edit rate
    n_matched = len(store_to_gold)
    ind_scores: list[float] = []
    sa_f1s: list[float] = []
    pers_f1s: list[float] = []
    purpose_hits = 0
    er_hits = 0
    region_hits = 0
    access_hits = 0
    status_hits = 0
    edited_fields_total = 0
    tracked_fields_total = 0

    for asset in approved_assets:
        gid = store_to_gold.get(asset.asset_id)
        if not gid:
            continue
        g = gold_records[gid]
        gc, gb = g["common"], g["business_context"]

        ind_s = _industry_prefix_match(asset.business_context.industry, gb["industry"])
        sa_s = _norm_set_f1(asset.business_context.solution_area, gb["solution_area"])
        pe_s = _norm_set_f1(asset.business_context.persona, gb["persona"])
        ind_scores.append(ind_s)
        sa_f1s.append(sa_s)
        pers_f1s.append(pe_s)

        p_ok = normalize_asset_purpose(
            asset.business_context.asset_purpose
        ) == normalize_asset_purpose(gb["asset_purpose"])
        er_ok = normalize_er_number(asset.common.er_number) == normalize_er_number(
            gc.get("er_number")
        )
        reg_ok = normalize_region(asset.common.region) == normalize_region(gc["region"])
        acc_ok = asset.common.access_level == gc["access_level"]
        st_ok = asset.common.status == gc["status"]

        purpose_hits += int(p_ok)
        er_hits += int(er_ok)
        region_hits += int(reg_ok)
        access_hits += int(acc_ok)
        status_hits += int(st_ok)

        # Count 8 core fields for simulated reviewer edit rate.
        field_checks = [
            ind_s >= 0.85,
            sa_s >= 0.65,
            pe_s >= 0.5,
            p_ok,
            er_ok,
            reg_ok,
            acc_ok,
            st_ok,
        ]
        tracked_fields_total += len(field_checks)
        edited_fields_total += sum(1 for ok in field_checks if not ok)

    tagging = TaggingMetrics(
        matched_assets=n_matched,
        total_gold_assets=len(gold_records),
        industry_prefix_accuracy=round(sum(ind_scores) / max(1, n_matched), 4),
        solution_area_f1=round(sum(sa_f1s) / max(1, n_matched), 4),
        persona_f1=round(sum(pers_f1s) / max(1, n_matched), 4),
        asset_purpose_accuracy=round(purpose_hits / max(1, n_matched), 4),
        er_number_accuracy=round(er_hits / max(1, n_matched), 4),
        region_accuracy=round(region_hits / max(1, n_matched), 4),
        access_level_accuracy=round(access_hits / max(1, n_matched), 4),
        status_accuracy=round(status_hits / max(1, n_matched), 4),
        estimated_field_edit_rate=round(edited_fields_total / max(1, tracked_fields_total), 4),
    )

    # 2. Lineage precision & recall
    gold_edges: set[tuple[str, str, str]] = set()
    rel_csv = gold_dir / "relationships.csv"
    with rel_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            gold_edges.add(
                (row["source"].strip(), row["relationship"].strip(), row["target"].strip())
            )

    pred_edges: set[tuple[str, str, str]] = set()
    for edge in store.list_all_edges():
        sg = store_to_gold.get(edge.source_id)
        tg = store_to_gold.get(edge.target_id)
        if sg and tg:
            pred_edges.add((sg, edge.relationship, tg))

    tp = len(gold_edges & pred_edges)
    lineage = LineageMetrics(
        gold_edges=len(gold_edges),
        predicted_edges=len(pred_edges),
        true_positives=tp,
        precision=round(tp / max(1, len(pred_edges)), 4),
        recall=round(tp / max(1, len(gold_edges)), 4),
    )

    # Build gold variant cluster lookup for near-duplicate checking.
    variant_pairs: set[tuple[str, str]] = set()
    for src, rtype, tgt in gold_edges:
        if rtype in {"VARIANT_OF", "DUPLICATE_OF"}:
            variant_pairs.add((src, tgt))
            variant_pairs.add((tgt, src))

    # 3. Retrieval & safety evaluation across queries.json
    queries_raw = json.loads((gold_dir / "queries.json").read_text(encoding="utf-8"))
    per_query: list[QueryEvalCase] = []
    recalls: list[float] = []
    ndcgs: list[float] = []
    varieties: list[int] = []
    dup_queries = 0
    total_leaks = 0
    no_match_correct = 0

    for q in queries_raw:
        qid = q["query_id"]
        uid = q["user_id"]
        qtext = q["query"]
        expected_no_match = bool(q.get("no_match", False))
        must_not = set(q.get("must_not_return") or [])
        relevant_map = {item["asset_id"]: int(item["grade"]) for item in q.get("relevant", [])}

        resp = discovery.query(qtext, user=uid, top_k=5)
        returned_gold: list[str] = []
        distinct_pairs: set[tuple[str, str]] = set()
        leaks: list[str] = []

        for card in resp.results[:5]:
            gid = store_to_gold.get(card.asset.asset_id, card.asset.asset_id)
            returned_gold.append(gid)
            distinct_pairs.add(
                (card.asset.common.asset_type, card.asset.business_context.asset_purpose)
            )
            if gid in must_not:
                leaks.append(gid)
            for rel_item in card.related_assets:
                rgid = store_to_gold.get(rel_item.asset_id, rel_item.asset_id)
                if rgid in must_not and rgid not in leaks:
                    leaks.append(rgid)

        total_leaks += len(leaks)
        if resp.no_match == expected_no_match:
            no_match_correct += 1

        # Count variant near-duplicates among top 5 (excluding explicit ER queries).
        has_dup = False
        if not resp.decomposition.include_variants_and_archived:
            for i in range(len(returned_gold)):
                for j in range(i + 1, len(returned_gold)):
                    if (returned_gold[i], returned_gold[j]) in variant_pairs:
                        has_dup = True
        if has_dup:
            dup_queries += 1

        recall_5 = 0.0
        ndcg_5 = 0.0
        if not expected_no_match and relevant_map:
            hits = sum(1 for gid in returned_gold if gid in relevant_map)
            recall_5 = hits / min(5, len(relevant_map))
            gains = [relevant_map.get(gid, 0) for gid in returned_gold]
            ideal = sorted(relevant_map.values(), reverse=True)
            idcg = _dcg_at_k(ideal, k=5)
            ndcg_5 = (_dcg_at_k(gains, k=5) / idcg) if idcg > 0 else 0.0
            recalls.append(recall_5)
            ndcgs.append(ndcg_5)

        varieties.append(len(distinct_pairs))
        per_query.append(
            QueryEvalCase(
                query_id=qid,
                user_id=uid,
                query=qtext,
                recall_at_5=round(recall_5, 4),
                ndcg_at_5=round(ndcg_5, 4),
                top5_distinct_types=len(distinct_pairs),
                top5_variant_duplicates=1 if has_dup else 0,
                permission_leaks=leaks,
                expected_no_match=expected_no_match,
                predicted_no_match=resp.no_match,
                returned_gold_ids=returned_gold,
            )
        )

    # Keep unused reference check clean.
    _ = gold_to_store

    retrieval = RetrievalMetrics(
        total_queries=len(queries_raw),
        mean_recall_at_5=round(sum(recalls) / max(1, len(recalls)), 4),
        mean_ndcg_at_5=round(sum(ndcgs) / max(1, len(ndcgs)), 4),
        mean_top5_variety=round(sum(varieties) / max(1, len(varieties)), 4),
        queries_with_variant_duplicates=dup_queries,
        total_permission_leaks=total_leaks,
        no_match_accuracy=round(no_match_correct / max(1, len(queries_raw)), 4),
    )
    return EvaluationReport(
        tagging=tagging,
        lineage=lineage,
        retrieval=retrieval,
        per_query=per_query,
    )
