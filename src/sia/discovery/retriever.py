"""Pre-ACL-filtered hybrid retrieval (vector + FTS5 + metadata/ER#) with 1-hop lineage expansion."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from sia.ingestion.taxonomy import normalize_er_number
from sia.llm.ports import EmbedPort
from sia.observability.tracer import TraceRecorder
from sia.schemas import AssetRecord, QueryDecomposition, QueryFilters
from sia.store.db import AssetStore
from sia.store.vector_index import EmbeddingDimensionMismatchError


class RetrievalCandidate(BaseModel):
    """Intermediate retrieval candidate carrying signal breakdown and match explanations."""

    asset: AssetRecord
    hybrid_score: float = 0.0
    vector_score: float = 0.0
    fts_score: float = 0.0
    metadata_score: float = 0.0
    lineage_boost: float = 0.0
    industry_matched: bool = False
    domain_aligned: bool = False
    matched_reasons: list[str] = Field(default_factory=list)


def _industry_match_score(query_industries: list[str], asset_industries: list[str]) -> float:
    """Score hierarchical industry match (exact > parent prefix > leaf overlap)."""
    best = 0.0
    for q_ind in query_industries:
        q_parts = [p.strip().lower() for p in q_ind.split(">") if p.strip()]
        if not q_parts:
            continue
        for a_ind in asset_industries:
            a_parts = [p.strip().lower() for p in a_ind.split(">") if p.strip()]
            if not a_parts:
                continue
            if q_parts == a_parts:
                return 1.0
            # Prefix match in either direction (e.g. "Manufacturing > Automotive" vs "... > EV")
            common_prefix = 0
            for qp, ap in zip(q_parts, a_parts, strict=False):
                if qp == ap:
                    common_prefix += 1
                else:
                    break
            if common_prefix >= 2:
                best = max(best, 0.85)
            elif common_prefix == 1:
                best = max(best, 0.6)
            elif q_parts[-1] in a_ind.lower() or a_parts[-1] in q_ind.lower():
                best = max(best, 0.5)
    return best


def _token_overlap(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def score_metadata_affinity(
    asset: AssetRecord,
    filters: QueryFilters,
    *,
    hard_filters: QueryFilters | None = None,
) -> tuple[float, bool, bool, list[str]]:
    """Compute metadata affinity, domain alignment, industry match flag, and match reasons."""
    c = asset.common
    b = asset.business_context
    score = 0.0
    reasons: list[str] = []
    domain_hit = False
    industry_hit = False

    target_er = normalize_er_number(
        (hard_filters.er_number if hard_filters else None) or filters.er_number
    )
    if target_er and c.er_number == target_er:
        score += 2.0
        domain_hit = True
        reasons.append(f"Engagement match: {target_er}")

    if filters.industry:
        ind_score = _industry_match_score(filters.industry, b.industry)
        if ind_score > 0:
            score += 1.5 * ind_score
            domain_hit = True
            industry_hit = True
            reasons.append(f"Industry: {', '.join(b.industry)}")
        elif any(ind.lower() == "cross-industry" for ind in b.industry):
            score += 0.15

    if filters.solution_area:
        asset_sa_low = {s.lower(): s for s in b.solution_area}
        matched_sa: list[str] = []
        for q_sa in filters.solution_area:
            if q_sa.lower() in asset_sa_low:
                score += 0.8
                matched_sa.append(asset_sa_low[q_sa.lower()])
            else:
                best_tok = max(
                    (_token_overlap(q_sa, a_sa) for a_sa in b.solution_area),
                    default=0.0,
                )
                if best_tok >= 0.4:
                    score += 0.45
                    matched_sa.append(q_sa)
        if matched_sa:
            domain_hit = True
            reasons.append(f"Solution area: {', '.join(dict.fromkeys(matched_sa))}")

    if filters.persona:
        asset_pers_low = {p.lower(): p for p in b.persona}
        matched_pers = [
            asset_pers_low[p.lower()] for p in filters.persona if p.lower() in asset_pers_low
        ]
        if matched_pers:
            score += 0.45
            reasons.append(f"Persona: {', '.join(matched_pers)}")

    if filters.region:
        q_regions_low = {r.lower() for r in filters.region}
        if c.region.lower() in q_regions_low:
            score += 0.45
            reasons.append(f"Region: {c.region}")
        elif c.region.lower() == "global":
            score += 0.2
            reasons.append("Region: Global")

    all_purposes = list(
        dict.fromkeys(filters.asset_purpose + (hard_filters.asset_purpose if hard_filters else []))
    )
    if all_purposes and any(b.asset_purpose.lower() == p.lower() for p in all_purposes):
        score += 1.35
        reasons.append(f"Purpose: {b.asset_purpose}")

    if filters.technology:
        tech_pool = {
            t.lower()
            for t in (
                b.technology
                + list(asset.asset_specific.get("languages") or [])
                + list(asset.asset_specific.get("frameworks") or [])
                + list(asset.asset_specific.get("databases") or [])
            )
        }
        matched_tech = [t for t in filters.technology if t.lower() in tech_pool]
        if matched_tech:
            score += 0.7 * len(matched_tech)
            domain_hit = True
            reasons.append(f"Technology: {', '.join(matched_tech)}")

    if filters.asset_type and c.asset_type in filters.asset_type:
        score += 0.4

    return round(score, 6), domain_hit, industry_hit, reasons


def _apply_hard_filters(accessible: dict[str, AssetRecord], hard: QueryFilters) -> set[str]:
    """Apply explicit hard constraints strictly within `accessible`."""
    selected: set[str] = set()
    target_er = normalize_er_number(hard.er_number)
    purposes_low = {p.lower() for p in hard.asset_purpose}

    for aid, asset in accessible.items():
        if target_er and asset.common.er_number != target_er:
            continue
        if purposes_low and asset.business_context.asset_purpose.lower() not in purposes_low:
            continue
        if hard.asset_type and asset.common.asset_type not in hard.asset_type:
            continue
        selected.add(aid)
    return selected


def retrieve_candidates(
    *,
    decomposition: QueryDecomposition,
    accessible_assets: dict[str, AssetRecord],
    store: AssetStore,
    embed_port: EmbedPort,
    tracer: TraceRecorder | None = None,
    trace_id: str = "",
    pool_limit: int = 25,
    rrf_k: int = 60,
) -> list[RetrievalCandidate]:
    """Execute pre-ACL-filtered hybrid retrieval (vector + FTS5 + metadata) + 1-hop lineage."""
    if not accessible_assets:
        return []

    narrowed_ids = _apply_hard_filters(accessible_assets, decomposition.hard_filters)
    if not narrowed_ids:
        return []

    # 1. Dense vector search
    vec_hits: list[tuple[str, float]] = []
    query_for_embed = decomposition.semantic_intent or decomposition.raw_query
    try:
        if tracer and trace_id:
            with tracer.step(
                trace_id=trace_id,
                flow="discovery",
                subject=decomposition.raw_query[:80],
                step_name="embed_query",
                tool_or_model=embed_port.model_id,
            ) as handle:
                q_vecs, usage = embed_port.embed([query_for_embed])
                handle.record_usage(
                    prompt_tokens=usage.prompt_tokens,
                    actual_cost_usd=usage.actual_cost_usd,
                    model=usage.model_used,
                )
        else:
            q_vecs, _ = embed_port.embed([query_for_embed])

        if q_vecs:
            vec_hits = store.search_vectors(
                q_vecs[0],
                expected_model_id=embed_port.model_id,
                allowed_ids=narrowed_ids,
                top_k=pool_limit,
            )
    except EmbeddingDimensionMismatchError as exc:
        if tracer and trace_id:
            tracer.emit(
                trace_id=trace_id,
                flow="discovery",
                subject=decomposition.raw_query[:80],
                step_name="vector_fallback",
                tool_or_model=embed_port.model_id,
                status="fallback",
                details={"reason": str(exc)},
            )

    # 2. Lexical FTS5 BM25 search
    fts_query_str = " ".join([decomposition.semantic_intent, *decomposition.lexical_terms]).strip()
    fts_hits = store.search_fts(fts_query_str, allowed_ids=narrowed_ids, top_k=pool_limit)

    # 3. Structured metadata affinity scoring (sorted for deterministic tie-breaking)
    meta_scores: dict[str, tuple[float, bool, bool, list[str]]] = {}
    for aid in sorted(narrowed_ids):
        meta_scores[aid] = score_metadata_affinity(
            accessible_assets[aid],
            decomposition.soft_filters,
            hard_filters=decomposition.hard_filters,
        )
    meta_ranked = sorted(
        ((aid, vals[0]) for aid, vals in meta_scores.items() if vals[0] > 0.0),
        key=lambda x: x[1],
        reverse=True,
    )[:pool_limit]

    # 4. Reciprocal Rank Fusion + metadata affinity bonus
    rrf_k_f = float(rrf_k)
    vec_rank = {aid: (rank, score) for rank, (aid, score) in enumerate(vec_hits, start=1)}
    fts_rank = {aid: (rank, score) for rank, (aid, score) in enumerate(fts_hits, start=1)}
    meta_rank = {aid: (rank, score) for rank, (aid, score) in enumerate(meta_ranked, start=1)}

    all_candidate_ids = sorted(set(vec_rank) | set(fts_rank) | set(meta_rank))
    if not all_candidate_ids and decomposition.hard_filters.er_number:
        all_candidate_ids = sorted(narrowed_ids)
    elif not all_candidate_ids:
        all_candidate_ids = sorted(narrowed_ids)[:pool_limit]

    candidates_by_id: dict[str, RetrievalCandidate] = {}
    for aid in all_candidate_ids:
        v_r, v_s = vec_rank.get(aid, (0, 0.0))
        f_r, f_s = fts_rank.get(aid, (0, 0.0))
        m_r, _ = meta_rank.get(aid, (0, 0.0))
        m_s, domain_hit, industry_hit, reasons = meta_scores[aid]

        rrf = 0.0
        if v_r:
            rrf += 1.0 / (rrf_k_f + v_r)
        if f_r:
            rrf += 1.0 / (rrf_k_f + f_r)
        if m_r:
            rrf += 1.2 / (rrf_k_f + m_r)

        # Normalize RRF into ~[0, 1] and blend with explicit metadata affinity.
        norm_rrf = rrf / (3.2 / (rrf_k_f + 1.0))
        hybrid = 0.65 * norm_rrf + 0.35 * min(1.0, m_s / 2.2)

        all_reasons = list(reasons)
        if f_s >= 0.45:
            all_reasons.append("Strong keyword match")
        if v_s >= 0.45 and not all_reasons:
            all_reasons.append("Semantic match")

        candidates_by_id[aid] = RetrievalCandidate(
            asset=accessible_assets[aid],
            hybrid_score=round(hybrid, 6),
            vector_score=v_s,
            fts_score=f_s,
            metadata_score=m_s,
            industry_matched=industry_hit,
            domain_aligned=domain_hit,
            matched_reasons=all_reasons,
        )

    ranked_base = sorted(candidates_by_id.values(), key=lambda c: c.hybrid_score, reverse=True)[:20]

    # 5. Accessible 1-hop lineage expansion around top anchors (only if hard filters allow)
    anchors = ranked_base[:4]
    for anchor in anchors:
        if len(candidates_by_id) >= pool_limit:
            break
        anchor_id = anchor.asset.asset_id
        neighbor_links: list[tuple[str, str]] = []
        for edge in store.list_edges_for_asset(anchor_id):
            if not decomposition.include_variants_and_archived and edge.relationship in {
                "VARIANT_OF",
                "DUPLICATE_OF",
                "SUPERSEDES",
            }:
                continue
            other_id = edge.target_id if edge.source_id == anchor_id else edge.source_id
            neighbor_links.append((other_id, edge.relationship))

        if anchor.asset.common.er_number:
            for peer in store.list_by_er_number(
                anchor.asset.common.er_number, review_status="APPROVED"
            ):
                if peer.asset_id != anchor_id:
                    neighbor_links.append(
                        (peer.asset_id, f"SAME_ER ({anchor.asset.common.er_number})")
                    )

        for neighbor_id, rel_label in neighbor_links:
            if neighbor_id not in narrowed_ids:
                continue
            if neighbor_id in candidates_by_id:
                existing_cand = candidates_by_id[neighbor_id]
                bonus = round(0.18 * anchor.hybrid_score, 6)
                existing_cand.lineage_boost = max(existing_cand.lineage_boost, bonus)
                existing_cand.hybrid_score = round(existing_cand.hybrid_score + bonus, 6)
                link_reason = f"Linked to {anchor.asset.common.title} ({rel_label})"
                if link_reason not in existing_cand.matched_reasons:
                    existing_cand.matched_reasons.append(link_reason)
                continue
            if len(candidates_by_id) >= pool_limit:
                break
            boost = round(0.55 * anchor.hybrid_score, 6)
            m_s, domain_hit, industry_hit, reasons = meta_scores[neighbor_id]
            candidates_by_id[neighbor_id] = RetrievalCandidate(
                asset=accessible_assets[neighbor_id],
                hybrid_score=boost,
                metadata_score=m_s,
                lineage_boost=boost,
                industry_matched=industry_hit,
                domain_aligned=domain_hit or anchor.domain_aligned,
                matched_reasons=reasons + [f"Linked to {anchor.asset.common.title} ({rel_label})"],
            )

    final_pool = sorted(candidates_by_id.values(), key=lambda c: c.hybrid_score, reverse=True)[
        :pool_limit
    ]
    return final_pool
