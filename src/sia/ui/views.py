"""Thin Streamlit tab views calling core IngestionService and DiscoveryService."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from sia.discovery import filter_accessible_assets
from sia.schemas import (
    AgentTraceStep,
    AssetType,
    CandidateRelationship,
    DiscoveryResponse,
    IngestionDraft,
    UserContext,
)
from sia.ui.context import UIRuntime

DEMO_QUERIES = {
    "Flow C — CIO Predictive Maintenance (EMEA)": (
        "I'm meeting the CIO of a European car maker next week about predictive maintenance. "
        "What can I show?"
    ),
    "ACL Check — KYC Document AI": "KYC onboarding automation with document AI for a bank",
    "ER-2041 Full Lineage": "Everything related to ER-2041",
    "Flow D — No Match Gap": "Public sector tax fraud detection",
}


def _confidence_label(draft: IngestionDraft, field_path: str) -> str:
    ann = draft.field_annotations.get(field_path)
    if ann is None:
        return ""
    tag = "LOW" if ann.confidence < 0.75 else "OK"
    return f"[{tag} {ann.confidence:.0%}] {ann.evidence}"


def _parse_csv(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def render_discovery_tab(runtime: UIRuntime, active_user: UserContext) -> None:
    """Render natural-language discovery, query decomposition, cards, and lineage."""
    st.subheader("Discovery Copilot")
    st.caption(
        f"Querying as **{active_user.name}** (`{active_user.user_id}` | "
        f"Region: `{active_user.region}` | Groups: `{', '.join(active_user.groups)}`)"
    )

    preset = st.selectbox(
        "Quick Demo Queries (optional)",
        options=["(Custom query)", *DEMO_QUERIES.keys()],
        key="disc_preset",
    )
    default_q = DEMO_QUERIES[preset] if preset in DEMO_QUERIES else ""

    with st.form("discovery_form"):
        query_text = st.text_input(
            "Ask for decks, case studies, reference architectures, or code accelerators",
            value=default_q,
            placeholder=(
                "e.g., I'm meeting the CIO of a European car maker about predictive maintenance"
            ),
        )
        top_k = st.slider(
            "Max results",
            min_value=1,
            max_value=10,
            value=min(10, max(1, runtime.settings.default_top_k)),
        )
        submitted = st.form_submit_button("Search Catalog", type="primary")

    if submitted and query_text.strip():
        try:
            resp = runtime.discovery.query(query_text.strip(), user=active_user, top_k=top_k)
            st.session_state["last_discovery"] = resp
        except Exception as exc:
            st.error(f"Discovery failed: {exc}")

    resp: DiscoveryResponse | None = st.session_state.get("last_discovery")
    if resp is None:
        return

    with st.expander("Query Decomposition & Retrieval Telemetry", expanded=False):
        st.json(resp.decomposition.model_dump())
        st.caption(
            f"Accessible candidates evaluated: {resp.total_accessible_candidates} | "
            f"Trace ID: `{resp.trace_id}`"
        )

    if resp.no_match:
        st.warning(resp.message)
    else:
        st.success(resp.message)

    for rank, card in enumerate(resp.results, start=1):
        c = card.asset.common
        b = card.asset.business_context
        tier_badge = "PARTIAL MATCH" if card.match_tier == "partial" else "STRONG MATCH"
        with st.container(border=True):
            cols = st.columns([5, 1])
            cols[0].markdown(
                f"### {rank}. {c.title}\n"
                f"`{c.asset_id}` · **{c.asset_type}** / **{b.asset_purpose}** · "
                f"Region: `{c.region}` · ER: `{c.er_number or 'N/A'}` · "
                f"ACL: `{c.access_level}` · Status: `{c.status}`"
            )
            cols[1].metric("Score", f"{card.score:.3f}", tier_badge)

            st.write(f"**Problem:** {b.business_problem or 'N/A'}")
            if b.outcomes:
                st.write("**Outcomes:** " + " | ".join(b.outcomes))
            st.write(
                f"**Industry:** {', '.join(b.industry) or 'N/A'} | "
                f"**Solution:** {', '.join(b.solution_area) or 'N/A'} | "
                f"**Persona:** {', '.join(b.persona) or 'N/A'} | "
                f"**Tech:** {', '.join(b.technology) or 'N/A'}"
            )
            st.info("**Why matched:** " + " · ".join(card.why_matched))

            if card.collapsed_variants:
                st.caption(
                    "Collapsed regional variants: "
                    + ", ".join(f"{v.asset_id} ({v.region})" for v in card.collapsed_variants)
                )
            if card.related_assets:
                st.write("**Related Assets (Lineage — ACL-filtered):**")
                for rel in card.related_assets:
                    st.markdown(
                        f"- `{rel.relationship}` ({rel.direction}) → **{rel.title}** "
                        f"(`{rel.asset_id}`, `{rel.asset_type}` / `{rel.asset_purpose}`)"
                    )


def render_ingestion_tab(runtime: UIRuntime, active_user: UserContext) -> None:
    """Render asset intake (Flows A/B), folder crawl, and human review form."""
    st.subheader("Ingestion Copilot & Human Review")
    intake_col, crawl_col = st.columns(2)

    with intake_col:
        st.markdown("#### Single Asset / Repo Intake (Flows A & B)")
        approved = runtime.ingestion.list_assets(approved_only=True)
        link_options = {"(None)": None}
        for a in approved:
            link_options[f"{a.asset_id} — {a.common.title} ({a.common.er_number or 'no ER'})"] = (
                a.asset_id
            )

        with st.form("single_intake_form"):
            asset_path = st.text_input(
                "Local file or repository path",
                placeholder="SIA_Starter_Pack/corpus/repos/telematics-pdm-accelerator",
            )
            source_loc = st.text_input(
                "Canonical source_location (optional)",
                placeholder="https://github.example.com/accelerators/telematics-pdm-accelerator",
            )
            c1, c2 = st.columns(2)
            er_hint = c1.text_input("Engagement Ref (optional)", placeholder="ER-2041")
            type_hint = c2.selectbox("Asset type override", ["auto", "deck", "pdf", "repo"])
            related_label = st.selectbox("Related existing asset (Flow B)", list(link_options))
            force_single = st.checkbox("Force re-extract even if unchanged")
            submit_single = st.form_submit_button("Extract & Draft Metadata", type="primary")

        if submit_single and asset_path.strip():
            resolved = Path(asset_path.strip())
            if not resolved.is_absolute():
                resolved = runtime.settings.project_root / resolved
            try:
                at: AssetType | None = None if type_hint == "auto" else type_hint  # type: ignore[assignment]
                res = runtime.ingestion.ingest_asset(
                    resolved,
                    source_location=source_loc.strip() or None,
                    asset_type=at,
                    er_number=er_hint.strip() or None,
                    related_to=link_options[related_label],
                    force=force_single,
                )
                if isinstance(res, IngestionDraft):
                    st.success(f"Drafted {res.asset_id} ({res.common.title}) → PENDING_REVIEW")
                elif res is not None:
                    st.info(f"Skipped unchanged approved asset {res.asset_id}.")
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")

    with crawl_col:
        st.markdown("#### Folder / Incremental Crawl")
        with st.form("folder_crawl_form"):
            folder_path = st.text_input(
                "Folder path to crawl",
                value="SIA_Starter_Pack/corpus",
            )
            auto_app = st.checkbox("Auto-approve drafts (for batch evaluation)", value=False)
            force_batch = st.checkbox("Force re-process unchanged files", value=False)
            submit_crawl = st.form_submit_button("Run Incremental Crawl")

        if submit_crawl and folder_path.strip():
            resolved_dir = Path(folder_path.strip())
            if not resolved_dir.is_absolute():
                resolved_dir = runtime.settings.project_root / resolved_dir
            try:
                summary = runtime.ingestion.ingest_folder(
                    resolved_dir,
                    force=force_batch,
                    auto_approve=auto_app,
                    editor=active_user.user_id,
                )
                st.success(
                    f"Scanned: {summary.scanned_assets} | Drafted: {summary.drafted} | "
                    f"Approved: {summary.approved} | Skipped: {summary.skipped_unchanged} | "
                    f"Failed: {summary.failed}"
                )
                if summary.errors:
                    st.error(summary.errors)
            except Exception as exc:
                st.error(f"Crawl failed: {exc}")

    st.divider()
    st.markdown("### Pending Human Review Queue")
    drafts = runtime.ingestion.list_pending_drafts()
    if not drafts:
        st.info("No drafts waiting for review.")
        return

    draft_labels = {f"{d.asset_id} — {d.common.title} ({d.common.asset_type})": d for d in drafts}
    selected_label = st.selectbox("Select draft to review", list(draft_labels))
    draft = draft_labels[selected_label]

    if draft.common.access_level == "client_confidential":
        st.warning(
            "Restricted Access Detected (`client_confidential`): verify `allowed_groups` "
            "before approving!"
        )

    low_conf = [
        f"`{fp}` ({ann.confidence:.0%})"
        for fp, ann in draft.field_annotations.items()
        if ann.confidence < runtime.settings.low_confidence_threshold
    ]
    if low_conf:
        st.info("Low-confidence fields to verify: " + ", ".join(low_conf))

    with st.form(f"review_form_{draft.asset_id}"):
        st.caption(f"Source: `{draft.common.location}` | Hash: `{draft.content_hash[:12]}...`")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Common Metadata**")
            title = st.text_input("Title", value=draft.common.title)
            er_num = st.text_input(
                "ER Number",
                value=draft.common.er_number or "",
                help=_confidence_label(draft, "common.er_number"),
            )
            region = st.selectbox(
                "Region",
                ["AMER", "EMEA", "APAC", "India", "Global"],
                index=["AMER", "EMEA", "APAC", "India", "Global"].index(draft.common.region)
                if draft.common.region in ["AMER", "EMEA", "APAC", "India", "Global"]
                else 4,
                help=_confidence_label(draft, "common.region"),
            )
            access_level = st.selectbox(
                "Access Level",
                ["public", "internal", "client_confidential"],
                index=["public", "internal", "client_confidential"].index(
                    draft.common.access_level
                ),
                help=_confidence_label(draft, "common.access_level"),
            )
            allowed_groups = st.text_input(
                "Allowed Groups (comma-separated)",
                value=", ".join(draft.common.allowed_groups),
            )
            status = st.selectbox(
                "Lifecycle Status",
                ["current", "superseded"],
                index=0 if draft.common.status == "current" else 1,
                help=_confidence_label(draft, "common.status"),
            )

        with col_b:
            st.markdown("**Business Context**")
            industry = st.text_input(
                "Industry (comma-separated hierarchy)",
                value=", ".join(draft.business_context.industry),
                help=_confidence_label(draft, "business_context.industry"),
            )
            solution_area = st.text_input(
                "Solution Area (comma-separated)",
                value=", ".join(draft.business_context.solution_area),
                help=_confidence_label(draft, "business_context.solution_area"),
            )
            persona = st.text_input(
                "Persona (comma-separated)",
                value=", ".join(draft.business_context.persona),
                help=_confidence_label(draft, "business_context.persona"),
            )
            asset_purpose = st.text_input(
                "Asset Purpose",
                value=draft.business_context.asset_purpose,
                help=_confidence_label(draft, "business_context.asset_purpose"),
            )
            customer = st.text_input(
                "Customer",
                value=draft.business_context.customer or "",
                help=_confidence_label(draft, "business_context.customer"),
            )
            technology = st.text_input(
                "Technology (comma-separated)",
                value=", ".join(draft.business_context.technology),
                help=_confidence_label(draft, "business_context.technology"),
            )

        business_problem = st.text_area(
            "Business Problem", value=draft.business_context.business_problem, height=80
        )
        outcomes = st.text_input(
            "Outcomes (pipe `|` separated)",
            value=" | ".join(draft.business_context.outcomes),
        )
        summary_txt = st.text_area("Compact Search Summary", value=draft.compact_summary, height=80)

        with st.expander("Deterministic Asset-Specific Attributes & Confidence Evidence"):
            st.json(draft.asset_specific)
            st.json({k: v.model_dump() for k, v in draft.field_annotations.items()})

        accepted_rels: list[CandidateRelationship] = []
        if draft.candidate_relationships:
            st.markdown("**Proposed Lineage Links**")
            for idx, cand in enumerate(draft.candidate_relationships):
                keep = st.checkbox(
                    f"`{cand.source_id}` **{cand.relationship}** `{cand.target_id}` "
                    f"(conf={cand.confidence:.2f}) — {cand.rationale}",
                    value=cand.accepted,
                    key=f"rel_{draft.asset_id}_{idx}",
                )
                accepted_rels.append(cand.model_copy(update={"accepted": keep}))

        btn_approve, btn_reject = st.columns(2)
        do_approve = btn_approve.form_submit_button("Approve & Commit", type="primary")
        do_reject = btn_reject.form_submit_button("Reject Draft")

    if do_approve:
        updated = draft.model_copy(deep=True)
        updated.common = updated.common.model_copy(
            update={
                "title": title.strip(),
                "er_number": er_num.strip() or None,
                "region": region,
                "access_level": access_level,
                "allowed_groups": _parse_csv(allowed_groups),
                "status": status,
            }
        )
        updated.business_context = updated.business_context.model_copy(
            update={
                "industry": _parse_csv(industry),
                "solution_area": _parse_csv(solution_area),
                "persona": _parse_csv(persona),
                "asset_purpose": asset_purpose.strip(),
                "customer": customer.strip() or None,
                "business_problem": business_problem.strip(),
                "outcomes": [o.strip() for o in outcomes.split("|") if o.strip()],
                "technology": _parse_csv(technology),
            }
        )
        updated.compact_summary = summary_txt.strip()
        updated.candidate_relationships = accepted_rels
        committed = runtime.ingestion.approve_draft(
            draft.asset_id, updated_draft=updated, editor=active_user.user_id
        )
        edits = runtime.store.list_review_edits(asset_id=committed.asset_id)
        st.success(f"Committed {committed.asset_id} as APPROVED ({len(edits)} total logged edits).")
        st.rerun()

    if do_reject:
        runtime.ingestion.reject_draft(draft.asset_id, editor=active_user.user_id)
        st.warning(f"Rejected {draft.asset_id}.")
        st.rerun()


def render_catalog_tab(runtime: UIRuntime, active_user: UserContext) -> None:
    """Render approved catalog, lineage graph table, and human review edit audit log."""
    st.subheader("Approved Catalog & Lineage")
    all_approved = runtime.ingestion.list_assets(approved_only=True)
    visible = list(filter_accessible_assets(active_user, all_approved).values())
    st.caption(
        f"Showing {len(visible)} accessible asset(s) out of {len(all_approved)} total approved."
    )

    if visible:
        rows = [
            {
                "asset_id": a.asset_id,
                "title": a.common.title,
                "type": a.common.asset_type,
                "purpose": a.business_context.asset_purpose,
                "er_number": a.common.er_number or "",
                "region": a.common.region,
                "access_level": a.common.access_level,
                "status": a.common.status,
                "industry": ", ".join(a.business_context.industry),
            }
            for a in visible
        ]
        st.dataframe(rows, width="stretch", hide_index=True)

        chosen_id = st.selectbox("Inspect 3-block metadata", [a.asset_id for a in visible])
        chosen = next(a for a in visible if a.asset_id == chosen_id)
        st.json(chosen.model_dump())

    edges = runtime.store.list_all_edges()
    visible_ids = {a.asset_id for a in visible}
    visible_edges = [
        e.model_dump() for e in edges if e.source_id in visible_ids and e.target_id in visible_ids
    ]
    st.markdown("#### Committed Lineage Edges (ACL-filtered)")
    st.dataframe(visible_edges, width="stretch", hide_index=True)

    edits = runtime.store.list_review_edits()
    st.markdown("#### Human Review Edit History")
    st.dataframe([e.model_dump() for e in edits], width="stretch", hide_index=True)


def _trace_cache_read_tokens(trace: AgentTraceStep) -> int:
    """Read cached prompt tokens from trace attributes or details metadata."""
    raw = getattr(trace, "cache_read_tokens", None)
    if raw is None:
        raw = trace.details.get("cache_read_tokens", trace.details.get("cached_tokens", 0))
    try:
        return int(raw or 0)
    except (TypeError, ValueError):
        return 0


def render_observability_tab(runtime: UIRuntime) -> None:
    """Render step-level agent telemetry, token breakdown, and logged content gaps."""
    st.subheader("Observability Traces & Content Gaps")
    traces = runtime.store.list_traces(limit=300)
    gaps = runtime.store.list_content_gaps(limit=100)

    input_tokens = sum(t.prompt_tokens for t in traces)
    output_tokens = sum(t.completion_tokens for t in traces)
    cache_read_tokens = sum(_trace_cache_read_tokens(t) for t in traces)
    total_tokens = input_tokens + output_tokens
    actual_cost = sum(t.actual_cost_usd for t in traces)
    fallbacks = sum(1 for t in traces if t.status == "fallback")

    r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
    r1_c1.metric("Trace Steps", len(traces))
    r1_c2.metric("Actual Spend", f"${actual_cost:.4f}")
    r1_c3.metric("Fallbacks", fallbacks)
    r1_c4.metric("Content Gaps", len(gaps))

    r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4)
    r2_c1.metric("Total Tokens", f"{total_tokens:,}")
    r2_c2.metric("Input Tokens", f"{input_tokens:,}")
    r2_c3.metric("Output Tokens", f"{output_tokens:,}")
    r2_c4.metric(
        "Cache Read Tokens",
        f"{cache_read_tokens:,}",
        help="Cached prompt tokens when reported in trace details/backend telemetry.",
    )

    flow_filter = st.selectbox("Filter traces by flow", ["all", "ingestion", "discovery", "eval"])
    shown = traces if flow_filter == "all" else [t for t in traces if t.flow == flow_filter]
    st.dataframe(
        [
            {
                "trace_id": t.trace_id,
                "flow": t.flow,
                "subject": t.subject,
                "step": t.step_name,
                "model_or_tool": t.tool_or_model,
                "latency_ms": t.latency_ms,
                "input_tokens": t.prompt_tokens,
                "output_tokens": t.completion_tokens,
                "cache_read_tokens": _trace_cache_read_tokens(t),
                "total_tokens": t.prompt_tokens + t.completion_tokens,
                "status": t.status,
                "fallback_from": t.fallback_from or "",
            }
            for t in shown
        ],
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### Logged Content Gaps (`no_match` Queries)")
    st.dataframe([g.model_dump() for g in gaps], width="stretch", hide_index=True)
