"""Semantic reranking, lifecycle suppression, regional variant deduplication, and variety mixing."""

from __future__ import annotations

from dataclasses import dataclass, field

from sia.discovery.retriever import RetrievalCandidate
from sia.llm.ports import RerankPort
from sia.observability.tracer import TraceRecorder
from sia.schemas import AssetRecord, QueryDecomposition, UserContext
from sia.store.db import AssetStore


@dataclass
class RerankedCandidate:
    """Candidate output after rerank scoring, dedup collapsing, and diversity selection."""

    candidate: RetrievalCandidate
    final_score: float
    rerank_score: float
    collapsed_peers: list[AssetRecord] = field(default_factory=list)


def _candidate_to_rerank_doc(asset: AssetRecord) -> str:
    c = asset.common
    b = asset.business_context
    return (
        f"{c.title} | Type: {c.asset_type} ({b.asset_purpose}) | ER: {c.er_number or 'None'} | "
        f"Region: {c.region} | Status: {c.status} | "
        f"Industry: {', '.join(b.industry)} | Solution: {', '.join(b.solution_area)} | "
        f"Persona: {', '.join(b.persona)} | Tech: {', '.join(b.technology)} | "
        f"Problem: {b.business_problem} | Summary: {asset.compact_summary}"
    )


def _collapse_variant_clusters(
    scored: list[RerankedCandidate],
    *,
    store: AssetStore,
    user: UserContext,
) -> list[RerankedCandidate]:
    """Collapse `VARIANT_OF` / `DUPLICATE_OF` clusters to one best regional representative."""
    assigned_cluster: dict[str, str] = {}
    clusters: dict[str, list[RerankedCandidate]] = {}

    for item in scored:
        aid = item.candidate.asset.asset_id
        if aid not in assigned_cluster:
            members = store.get_variant_cluster_ids(aid)
            cluster_key = min(members)
            for member_id in members:
                assigned_cluster[member_id] = cluster_key
        key = assigned_cluster[aid]
        clusters.setdefault(key, []).append(item)

    winners: list[RerankedCandidate] = []
    user_region_low = user.region.strip().lower()

    for members in clusters.values():
        if len(members) == 1:
            winners.append(members[0])
            continue

        members_sorted = sorted(members, key=lambda x: x.final_score, reverse=True)
        best_score = members_sorted[0].final_score

        # Prefer a current regional variant matching the querying rep when scores are competitive.
        regional_match = next(
            (
                m
                for m in members_sorted
                if m.candidate.asset.common.status == "current"
                and m.candidate.asset.common.region.strip().lower() == user_region_low
                and m.final_score >= 0.65 * best_score
            ),
            None,
        )
        winner = regional_match or members_sorted[0]
        peers = [
            m.candidate.asset
            for m in members_sorted
            if m.candidate.asset.asset_id != winner.candidate.asset.asset_id
        ]
        winner.collapsed_peers = peers
        if (
            regional_match is not None
            and f"Region: {winner.candidate.asset.common.region}"
            not in winner.candidate.matched_reasons
        ):
            winner.candidate.matched_reasons.append(f"Regional variant preferred for {user.region}")
        winners.append(winner)

    winners.sort(key=lambda x: x.final_score, reverse=True)
    return winners


def rerank_and_diversify(
    *,
    candidates: list[RetrievalCandidate],
    decomposition: QueryDecomposition,
    user: UserContext,
    store: AssetStore,
    rerank_port: RerankPort,
    tracer: TraceRecorder | None = None,
    trace_id: str = "",
    top_k: int = 5,
) -> list[RerankedCandidate]:
    """Score candidates with `RerankPort`, dedup variants, suppress superseded, and mix types."""
    if not candidates:
        return []

    docs = [_candidate_to_rerank_doc(c.asset) for c in candidates]
    rerank_scores: dict[int, float] = {}

    if tracer and trace_id:
        with tracer.step(
            trace_id=trace_id,
            flow="discovery",
            subject=decomposition.raw_query[:80],
            step_name="rerank",
            tool_or_model=rerank_port.model_id,
        ) as handle:
            ranked_items, usage = rerank_port.rerank(decomposition.raw_query, docs, top_n=len(docs))
            handle.record_usage(
                prompt_tokens=usage.prompt_tokens,
                actual_cost_usd=usage.actual_cost_usd,
                model=usage.model_used,
                fallback_from=usage.fallback_from,
            )
    else:
        ranked_items, _ = rerank_port.rerank(decomposition.raw_query, docs, top_n=len(docs))

    for item in ranked_items:
        rerank_scores[item.index] = item.relevance_score

    # Preserve absolute reranker confidence rather than inflating weak scores when max < 0.5.
    scale = max(max(rerank_scores.values(), default=0.0), 0.6)
    scored: list[RerankedCandidate] = []

    for idx, cand in enumerate(candidates):
        raw_rr = rerank_scores.get(idx, 0.0)
        norm_rr = min(1.0, max(0.0, raw_rr / scale))
        blended = 0.55 * cand.hybrid_score + 0.45 * norm_rr

        if (
            cand.asset.common.status == "superseded"
            and not decomposition.include_variants_and_archived
        ):
            blended *= 0.15

        scored.append(
            RerankedCandidate(
                candidate=cand,
                final_score=round(blended, 6),
                rerank_score=round(raw_rr, 6),
            )
        )

    scored.sort(key=lambda x: x.final_score, reverse=True)

    if not decomposition.include_variants_and_archived:
        # Remove superseded items completely when strong current alternatives exist.
        current_items = [s for s in scored if s.candidate.asset.common.status == "current"]
        if current_items:
            scored = current_items
        scored = _collapse_variant_clusters(scored, store=store, user=user)
        return _select_diverse_top_k(scored, decomposition=decomposition, top_k=top_k)

    # For explicit ER# or archive queries, return the full engagement set ordered cleanly.
    return (
        scored[: max(top_k, len(scored))]
        if decomposition.hard_filters.er_number
        else scored[:top_k]
    )


def _select_diverse_top_k(
    scored: list[RerankedCandidate],
    *,
    decomposition: QueryDecomposition,
    top_k: int,
) -> list[RerankedCandidate]:
    """Apply gentle diminishing-returns penalty per `(asset_type, asset_purpose)` to vary Top-K."""
    if decomposition.hard_filters.asset_purpose or decomposition.hard_filters.asset_type:
        return scored[:top_k]

    requested_purposes = {p.lower() for p in decomposition.soft_filters.asset_purpose}
    remaining = list(scored)
    selected: list[RerankedCandidate] = []
    seen_buckets: dict[tuple[str, str], int] = {}

    while remaining and len(selected) < top_k:
        best_idx = 0
        best_adj = -1.0
        for idx, item in enumerate(remaining):
            purpose = item.candidate.asset.business_context.asset_purpose
            bucket = (item.candidate.asset.common.asset_type, purpose)
            prior = seen_buckets.get(bucket, 0)
            # Do not penalize repeated items of a purpose the user explicitly asked for.
            penalty = 1.0 if purpose.lower() in requested_purposes else (0.82**prior)
            adjusted = item.final_score * penalty
            if adjusted > best_adj:
                best_adj = adjusted
                best_idx = idx
        chosen = remaining.pop(best_idx)
        chosen_bucket = (
            chosen.candidate.asset.common.asset_type,
            chosen.candidate.asset.business_context.asset_purpose,
        )
        seen_buckets[chosen_bucket] = seen_buckets.get(chosen_bucket, 0) + 1
        selected.append(chosen)

    return selected
