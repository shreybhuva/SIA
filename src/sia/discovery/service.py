"""Public DiscoveryService uniting RBAC, decomposition, hybrid retrieval, rerank, and gaps."""

from __future__ import annotations

import re
import uuid

from sia.config import Settings
from sia.discovery.acl import filter_accessible_assets, load_users
from sia.discovery.decomposer import decompose_query
from sia.discovery.reranker import RerankedCandidate, rerank_and_diversify
from sia.discovery.retriever import retrieve_candidates
from sia.llm.ports import ChatPort, EmbedPort, RerankPort
from sia.observability.tracer import TraceRecorder
from sia.schemas import (
    AssetRecord,
    ContentGapRecord,
    DiscoveryResponse,
    DiscoveryResultCard,
    QueryDecomposition,
    RelatedAssetSummary,
    UserContext,
)
from sia.store.db import AssetStore

QUERY_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "what",
        "can",
        "show",
        "any",
        "anything",
        "about",
        "have",
        "only",
        "related",
        "everything",
        "meeting",
        "next",
        "week",
    }
)


def _query_term_coverage(raw_query: str, asset: AssetRecord) -> float:
    """Measure what share of substantive query tokens appear in `asset`'s indexed fields."""
    q_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", raw_query.lower())
        if len(tok) > 2 and tok not in QUERY_STOPWORDS
    }
    if not q_tokens:
        return 1.0
    c = asset.common
    b = asset.business_context
    doc_text = " ".join(
        [
            c.title,
            c.er_number or "",
            c.region,
            " ".join(b.industry),
            " ".join(b.solution_area),
            " ".join(b.persona),
            b.asset_purpose,
            b.customer or "",
            b.business_problem,
            " ".join(b.outcomes),
            " ".join(b.technology),
            asset.compact_summary,
        ]
    ).lower()
    doc_tokens = set(re.findall(r"[a-z0-9]+", doc_text))
    hits = sum(1 for tok in q_tokens if tok in doc_tokens)
    return hits / len(q_tokens)


def _to_related_summary(
    asset: AssetRecord,
    *,
    relationship: str,
    direction: str,
) -> RelatedAssetSummary:
    return RelatedAssetSummary(
        asset_id=asset.asset_id,
        title=asset.common.title,
        asset_type=asset.common.asset_type,
        asset_purpose=asset.business_context.asset_purpose,
        relationship=relationship,
        direction=direction,  # type: ignore[arg-type]
        er_number=asset.common.er_number,
        status=asset.common.status,
        access_level=asset.common.access_level,
        region=asset.common.region,
    )


class DiscoveryService:
    """High-level read-path service shared by Streamlit, CLI, and future FastAPI APIs."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: AssetStore,
        chat_port: ChatPort,
        embed_port: EmbedPort,
        rerank_port: RerankPort,
        tracer: TraceRecorder | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._chat = chat_port
        self._embed = embed_port
        self._rerank = rerank_port
        self._tracer = tracer

    def resolve_user(self, user: UserContext | str) -> UserContext:
        """Resolve a `UserContext` directly or by looking up `user_id` in `users.csv`."""
        if isinstance(user, UserContext):
            return user
        users = load_users(self._settings.resolved_users_path())
        if user not in users:
            raise ValueError(f"Unknown user_id '{user}'.")
        return users[user]

    def query(
        self,
        raw_query: str,
        *,
        user: UserContext | str,
        top_k: int | None = None,
    ) -> DiscoveryResponse:
        """Execute permission-enforced hybrid discovery with lineage hydration and gap logging."""
        effective_top_k = top_k if top_k is not None else self._settings.default_top_k
        user_ctx = self.resolve_user(user)
        trace_id = self._tracer.new_trace_id("disc") if self._tracer else "disc-0"

        # Stage 1: Deterministic RBAC pre-filtering over APPROVED assets.
        if self._tracer:
            with self._tracer.step(
                trace_id=trace_id,
                flow="discovery",
                subject=raw_query[:80],
                step_name="acl_prefilter",
                tool_or_model="rbac_access_rules",
            ) as handle:
                approved_assets = self._store.list_assets(review_status="APPROVED")
                accessible = filter_accessible_assets(user_ctx, approved_assets)
                handle.details["approved_total"] = len(approved_assets)
                handle.details["accessible_total"] = len(accessible)
        else:
            approved_assets = self._store.list_assets(review_status="APPROVED")
            accessible = filter_accessible_assets(user_ctx, approved_assets)

        # Stage 2: Query Decomposition
        decomposition = decompose_query(
            raw_query,
            chat_port=self._chat,
            settings=self._settings,
            tracer=self._tracer,
            trace_id=trace_id,
        )

        # Stage 3: Pre-filtered Hybrid Retrieval + 1-hop accessible lineage expansion
        candidates = retrieve_candidates(
            decomposition=decomposition,
            accessible_assets=accessible,
            store=self._store,
            embed_port=self._embed,
            tracer=self._tracer,
            trace_id=trace_id,
            pool_limit=self._settings.candidate_pool_limit,
            rrf_k=self._settings.rrf_k,
        )

        # Stage 4: Rerank, superseded suppression, regional variant dedup, and variety mixing
        reranked = rerank_and_diversify(
            candidates=candidates,
            decomposition=decomposition,
            user=user_ctx,
            store=self._store,
            rerank_port=self._rerank,
            tracer=self._tracer,
            trace_id=trace_id,
            top_k=effective_top_k,
        )

        # Stage 5: No-match check, gap logging, and ACL-safe card hydration
        is_no_match = self._detect_no_match(raw_query, decomposition, reranked)
        if is_no_match:
            top_score = reranked[0].final_score if reranked else 0.0
            self._log_content_gap(
                raw_query=raw_query,
                user_id=user_ctx.user_id,
                decomposition=decomposition,
                top_score=top_score,
                trace_id=trace_id,
            )
            partial_items = reranked[:3]
            cards = [
                self._build_card(item, accessible=accessible, match_tier="partial")
                for item in partial_items
            ]
            msg = (
                "No strong matching assets were found in the catalog for this request. "
                "The query has been logged as a content gap."
            )
            if cards:
                msg += " Closest partial matches are shown below."
            return DiscoveryResponse(
                query=raw_query,
                user_id=user_ctx.user_id,
                decomposition=decomposition,
                results=cards,
                no_match=True,
                message=msg,
                total_accessible_candidates=len(candidates),
                trace_id=trace_id,
            )

        cards = [
            self._build_card(item, accessible=accessible, match_tier="strong") for item in reranked
        ]
        return DiscoveryResponse(
            query=raw_query,
            user_id=user_ctx.user_id,
            decomposition=decomposition,
            results=cards,
            no_match=False,
            message=f"Found {len(cards)} matching asset(s).",
            total_accessible_candidates=len(candidates),
            trace_id=trace_id,
        )

    def _detect_no_match(
        self,
        raw_query: str,
        decomposition: QueryDecomposition,
        reranked: list[RerankedCandidate],
    ) -> bool:
        if not reranked:
            return True
        if decomposition.hard_filters.er_number:
            return False

        top = reranked[0]
        top_cov = max(
            (_query_term_coverage(raw_query, item.candidate.asset) for item in reranked[:2]),
            default=0.0,
        )
        # If the query names a target industry that zero top candidates matched
        # (even Cross-Industry) and lexical term coverage is low, flag a content gap.
        if decomposition.soft_filters.industry:
            any_industry = any(item.candidate.industry_matched for item in reranked[:3])
            if not any_industry and top_cov <= 0.50:
                return True

        best_signal = max(top.rerank_score, top.candidate.vector_score)
        if (
            best_signal < self._settings.no_match_threshold
            and not any(item.candidate.domain_aligned for item in reranked[:2])
            and top_cov < 0.35
        ):
            return True

        return False

    def _log_content_gap(
        self,
        *,
        raw_query: str,
        user_id: str,
        decomposition: QueryDecomposition,
        top_score: float,
        trace_id: str,
    ) -> None:
        gap = ContentGapRecord(
            gap_id=f"gap-{uuid.uuid4().hex[:12]}",
            query=raw_query,
            user_id=user_id,
            decomposed_filters={
                "soft": decomposition.soft_filters.model_dump(),
                "hard": decomposition.hard_filters.model_dump(),
            },
            top_score=round(top_score, 6),
        )
        self._store.record_content_gap(gap)
        if self._tracer:
            self._tracer.emit(
                trace_id=trace_id,
                flow="discovery",
                subject=raw_query[:80],
                step_name="log_content_gap",
                tool_or_model="content_gaps",
                details={"gap_id": gap.gap_id, "top_score": top_score},
            )

    def _build_card(
        self,
        item: RerankedCandidate,
        *,
        accessible: dict[str, AssetRecord],
        match_tier: str,
    ) -> DiscoveryResultCard:
        asset = item.candidate.asset
        aid = asset.asset_id

        # Re-check ACL for every linked neighbor so confidential assets never leak in lineage!
        related: list[RelatedAssetSummary] = []
        seen_rel_keys: set[tuple[str, str]] = set()

        for edge in self._store.list_edges_for_asset(aid):
            if edge.source_id == aid:
                other_id = edge.target_id
                direction = "outgoing"
            else:
                other_id = edge.source_id
                direction = "incoming"
            other_asset = accessible.get(other_id)
            if other_asset is None:
                continue
            key = (other_id, edge.relationship)
            if key not in seen_rel_keys:
                seen_rel_keys.add(key)
                related.append(
                    _to_related_summary(
                        other_asset, relationship=edge.relationship, direction=direction
                    )
                )

        if asset.common.er_number:
            for peer in accessible.values():
                if (
                    peer.asset_id != aid
                    and peer.common.er_number == asset.common.er_number
                    and not any(r.asset_id == peer.asset_id for r in related)
                ):
                    related.append(
                        _to_related_summary(
                            peer,
                            relationship=f"SAME_ER ({asset.common.er_number})",
                            direction="same_er",
                        )
                    )

        collapsed = [
            _to_related_summary(peer, relationship="VARIANT_OF", direction="incoming")
            for peer in item.collapsed_peers
            if peer.asset_id in accessible
        ]

        reasons = list(dict.fromkeys(item.candidate.matched_reasons))
        if not reasons:
            reasons = [
                f"Semantic similarity ({item.candidate.vector_score:.2f})"
                if item.candidate.vector_score > 0
                else "Closest available catalog asset"
            ]

        return DiscoveryResultCard(
            asset=asset,
            score=item.final_score,
            match_tier=match_tier,  # type: ignore[arg-type]
            why_matched=reasons,
            related_assets=related,
            collapsed_variants=collapsed,
        )
