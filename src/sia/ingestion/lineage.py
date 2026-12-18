"""Cross-asset lineage proposal using engagement refs, entity overlap, and series heuristics."""

from __future__ import annotations

import re

from sia.schemas import AssetRecord, CandidateRelationship, IngestionDraft

STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "pitch",
        "deck",
        "case",
        "study",
        "solution",
        "brief",
        "edition",
        "v1",
        "v2",
        "v3",
        "final",
        "draft",
        "accelerator",
        "internal",
    }
)

CUSTOMER_GENERIC_TOKENS = frozenset(
    {
        "bank",
        "mutual",
        "health",
        "logistics",
        "minerals",
        "grocers",
        "mobile",
        "life",
        "fiber",
        "networks",
        "industrial",
        "private",
        "federal",
        "group",
        "services",
        "systems",
        "solutions",
        "technologies",
        "holdings",
        "partners",
        "industries",
        "capital",
        "insurance",
        "telecom",
        "retail",
        "manufacturing",
        "inc",
        "corp",
        "ltd",
        "company",
    }
)


def _tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) > 2 and tok not in STOPWORDS
    }


def _distinctive_customer_tokens(customer: str | None) -> set[str]:
    if not customer:
        return set()
    low = customer.strip().lower()
    if low in {"confidential", "none", "n/a", "null", "unknown"}:
        return set()
    return _tokens(low) - CUSTOMER_GENERIC_TOKENS


def _title_stem_tokens(title: str) -> set[str]:
    cleaned = re.sub(r"\b20\d{2}\b|\bv\d+\b", " ", title.lower())
    return _tokens(cleaned)


def _year_of(date_str: str | None, title: str) -> int | None:
    if date_str:
        m = re.match(r"(\d{4})", date_str)
        if m:
            return int(m.group(1))
    m2 = re.search(r"\b(20\d{2})\b", title)
    return int(m2.group(1)) if m2 else None


def _is_workshop_or_preliminary(asset: AssetRecord | IngestionDraft) -> bool:
    purpose = asset.business_context.asset_purpose.lower()
    title = asset.common.title.lower()
    return purpose == "proposal" or "workshop" in title or "discovery" in title


def _is_regional_edition(asset: AssetRecord | IngestionDraft) -> bool:
    """Identify regional adaptation decks that should link to a canonical master deck."""
    if asset.common.variant_of:
        return True
    name_blob = f"{asset.common.title} {asset.common.file_name}".lower()
    if "edition" in name_blob or "shared by " in asset.common.location.lower():
        return True
    return bool(re.search(r"(?:^|[\s_\-(])(amer|apac|emea|india)(?:[\s_\-).]|$)", name_blob))


def _customers_match(new_draft: IngestionDraft, peer: AssetRecord) -> bool:
    """Match distinctive customer names without colliding on generic words like 'Bank'."""
    new_toks = _distinctive_customer_tokens(new_draft.business_context.customer)
    peer_toks = _distinctive_customer_tokens(peer.business_context.customer)
    if new_toks and peer_toks:
        return bool(new_toks & peer_toks)

    # Catch repos where `customer` is missing/Confidential but title/APIs carry the client name.
    new_is_repo = new_draft.common.asset_type == "repo"
    peer_is_repo = peer.common.asset_type == "repo"
    if new_is_repo and peer_toks:
        apis = " ".join(str(x) for x in new_draft.asset_specific.get("apis_called") or [])
        repo_blob = f"{new_draft.common.title} {apis} {new_draft.compact_summary}".lower()
        return any(tok in repo_blob for tok in peer_toks)
    if peer_is_repo and new_toks:
        apis = " ".join(str(x) for x in peer.asset_specific.get("apis_called") or [])
        repo_blob = f"{peer.common.title} {apis} {peer.compact_summary}".lower()
        return any(tok in repo_blob for tok in new_toks)
    return False


def _canonical_master_by_er(existing_assets: list[AssetRecord]) -> dict[str, str]:
    """Select one canonical non-variant Pitch deck ID per `er_number` when present."""
    candidates_by_er: dict[str, list[AssetRecord]] = {}
    for asset in existing_assets:
        er = asset.common.er_number
        if (
            er
            and asset.common.asset_type == "deck"
            and asset.business_context.asset_purpose == "Pitch"
            and asset.common.status == "current"
        ):
            candidates_by_er.setdefault(er, []).append(asset)

    masters: dict[str, str] = {}
    for er, decks in candidates_by_er.items():
        ranked = sorted(
            decks,
            key=lambda d: (
                _is_regional_edition(d),
                "final/" not in d.common.location.lower(),
                d.common.region != "EMEA",
                d.asset_id,
            ),
        )
        masters[er] = ranked[0].asset_id
    return masters


def _infer_pair_edges(
    new_draft: IngestionDraft,
    peer: AssetRecord,
    *,
    canonical_master_id: str | None = None,
) -> list[CandidateRelationship]:
    """Infer directed relationships between `new_draft` and one existing asset `peer`."""
    edges: list[CandidateRelationship] = []
    nc, nb = new_draft.common, new_draft.business_context
    pc, pb = peer.common, peer.business_context

    same_er = bool(nc.er_number and pc.er_number and nc.er_number == pc.er_number)
    cust_match = _customers_match(new_draft, peer)

    new_text_toks = _tokens(f"{nc.title} {new_draft.compact_summary}")
    peer_text_toks = _tokens(f"{pc.title} {peer.compact_summary}")
    overlap = new_text_toks & peer_text_toks
    jaccard = len(overlap) / max(1, len(new_text_toks | peer_text_toks))

    new_stem = _title_stem_tokens(nc.title)
    peer_stem = _title_stem_tokens(pc.title)
    title_jaccard = len(new_stem & peer_stem) / max(1, len(new_stem | peer_stem))

    if not (same_er or cust_match or jaccard >= 0.35 or title_jaccard >= 0.65):
        return edges

    reason_base = (
        f"Shared engagement {nc.er_number}"
        if same_er
        else (
            f"Shared customer '{nb.customer or pb.customer}'"
            if cust_match
            else "Strong topic/series overlap"
        )
    )

    is_peer_canonical = (canonical_master_id is None) or (peer.asset_id == canonical_master_id)
    peer_is_regional = _is_regional_edition(peer)
    draft_is_regional = _is_regional_edition(new_draft)

    # 1. Case study <-> Master Pitch deck
    if nb.asset_purpose == "Case study" and pb.asset_purpose == "Pitch" and pc.status == "current":
        if not peer_is_regional and is_peer_canonical:
            edges.append(
                CandidateRelationship(
                    source_id=new_draft.asset_id,
                    relationship="CASE_STUDY_OF",
                    target_id=peer.asset_id,
                    confidence=0.92 if same_er else 0.78,
                    rationale=f"{reason_base}: case study documents pitch engagement",
                )
            )
    elif (
        pb.asset_purpose == "Case study" and nb.asset_purpose == "Pitch" and pc.status == "current"
    ):
        if nc.status == "current" and not draft_is_regional and (same_er or cust_match):
            edges.append(
                CandidateRelationship(
                    source_id=peer.asset_id,
                    relationship="CASE_STUDY_OF",
                    target_id=new_draft.asset_id,
                    confidence=0.90 if same_er else 0.75,
                    rationale=f"{reason_base}: case study documents pitch engagement",
                )
            )

    # 2. Accelerator repo <-> Master Pitch deck (IMPLEMENTS and REFERENCES)
    if nc.asset_type == "repo" and pb.asset_purpose == "Pitch" and pc.status == "current":
        if not peer_is_regional and is_peer_canonical:
            edges.append(
                CandidateRelationship(
                    source_id=new_draft.asset_id,
                    relationship="IMPLEMENTS",
                    target_id=peer.asset_id,
                    confidence=0.90 if same_er else 0.78,
                    rationale=f"{reason_base}: accelerator implements solution in pitch",
                )
            )
            if same_er and any(
                k in peer.compact_summary.lower() for k in ("code", "accelerator", "repo", "api")
            ):
                edges.append(
                    CandidateRelationship(
                        source_id=peer.asset_id,
                        relationship="REFERENCES",
                        target_id=new_draft.asset_id,
                        confidence=0.82,
                        rationale=f"{reason_base}: pitch references accelerator code",
                    )
                )
    elif (
        nb.asset_purpose == "Pitch"
        and not draft_is_regional
        and nc.status == "current"
        and pc.asset_type == "repo"
    ):
        edges.append(
            CandidateRelationship(
                source_id=peer.asset_id,
                relationship="IMPLEMENTS",
                target_id=new_draft.asset_id,
                confidence=0.88 if same_er else 0.78,
                rationale=f"{reason_base}: accelerator implements solution in pitch",
            )
        )
        if same_er and any(
            k in new_draft.compact_summary.lower() for k in ("code", "accelerator", "repo", "api")
        ):
            edges.append(
                CandidateRelationship(
                    source_id=new_draft.asset_id,
                    relationship="REFERENCES",
                    target_id=peer.asset_id,
                    confidence=0.82,
                    rationale=f"{reason_base}: pitch references accelerator code",
                )
            )

    # 3. Discovery/Proposal PRECEDES Pitch (allow ER# or distinctive customer match)
    if (
        (same_er or cust_match)
        and _is_workshop_or_preliminary(new_draft)
        and pb.asset_purpose == "Pitch"
    ):
        if not peer_is_regional:
            edges.append(
                CandidateRelationship(
                    source_id=new_draft.asset_id,
                    relationship="PRECEDES",
                    target_id=peer.asset_id,
                    confidence=0.86,
                    rationale=f"{reason_base}: discovery/proposal precedes final pitch",
                )
            )
    elif (
        (same_er or cust_match)
        and _is_workshop_or_preliminary(peer)
        and nb.asset_purpose == "Pitch"
    ):
        if not draft_is_regional:
            edges.append(
                CandidateRelationship(
                    source_id=peer.asset_id,
                    relationship="PRECEDES",
                    target_id=new_draft.asset_id,
                    confidence=0.86,
                    rationale=f"{reason_base}: discovery/proposal precedes final pitch",
                )
            )

    # 4. Version supersession (SUPERSEDES) — order-independent and anchored to master!
    series_match = same_er or jaccard >= 0.40 or title_jaccard >= 0.65
    if nc.asset_type == pc.asset_type and nb.asset_purpose == pb.asset_purpose and series_match:
        if nc.status == "current" and pc.status == "superseded" and not draft_is_regional:
            edges.append(
                CandidateRelationship(
                    source_id=new_draft.asset_id,
                    relationship="SUPERSEDES",
                    target_id=peer.asset_id,
                    confidence=0.92,
                    rationale=f"Current asset supersedes archived/older version ({pc.file_name})",
                )
            )
        elif nc.status == "superseded" and pc.status == "current" and not peer_is_regional:
            edges.append(
                CandidateRelationship(
                    source_id=peer.asset_id,
                    relationship="SUPERSEDES",
                    target_id=new_draft.asset_id,
                    confidence=0.92,
                    rationale=f"Current asset ({pc.file_name}) supersedes archived/older version",
                )
            )
        elif (
            nc.status == "current"
            and pc.status == "current"
            and not draft_is_regional
            and not peer_is_regional
            and (jaccard >= 0.55 or title_jaccard >= 0.80)
        ):
            ny = _year_of(nc.updated_date or nc.created_date, nc.title)
            py = _year_of(pc.updated_date or pc.created_date, pc.title)
            if ny and py and ny != py and nc.region == pc.region:
                newer, older = (
                    (new_draft.asset_id, peer.asset_id)
                    if ny > py
                    else (peer.asset_id, new_draft.asset_id)
                )
                edges.append(
                    CandidateRelationship(
                        source_id=newer,
                        relationship="SUPERSEDES",
                        target_id=older,
                        confidence=0.84,
                        rationale=f"Newer {max(ny, py)} edition supersedes {min(ny, py)} edition",
                    )
                )

    # 5. Regional editions (VARIANT_OF) — anchor strictly toward non-regional canonical master!
    if (
        same_er
        and nc.asset_type == "deck"
        and pc.asset_type == "deck"
        and nb.asset_purpose == "Pitch"
        and pb.asset_purpose == "Pitch"
        and nc.status == "current"
        and pc.status == "current"
        and nc.region != pc.region
    ):
        if draft_is_regional and not peer_is_regional and is_peer_canonical:
            edges.append(
                CandidateRelationship(
                    source_id=new_draft.asset_id,
                    relationship="VARIANT_OF",
                    target_id=peer.asset_id,
                    confidence=0.92,
                    rationale=f"{reason_base}: {nc.region} regional variant of {pc.region} master",
                )
            )
        elif peer_is_regional and not draft_is_regional:
            edges.append(
                CandidateRelationship(
                    source_id=peer.asset_id,
                    relationship="VARIANT_OF",
                    target_id=new_draft.asset_id,
                    confidence=0.92,
                    rationale=f"{reason_base}: {pc.region} regional variant of {nc.region} master",
                )
            )

    return edges


def propose_relationships(
    draft: IngestionDraft,
    existing_assets: list[AssetRecord],
    *,
    explicit_related_to: str | None = None,
) -> list[CandidateRelationship]:
    """Generate deduplicated candidate lineage edges for `draft` against stored catalog assets."""
    seen: set[tuple[str, str, str]] = set()
    proposed: list[CandidateRelationship] = []
    masters_by_er = _canonical_master_by_er(existing_assets)

    def _add(rel: CandidateRelationship) -> None:
        key = (rel.source_id, rel.relationship, rel.target_id)
        if rel.source_id == rel.target_id or key in seen:
            return
        seen.add(key)
        proposed.append(rel)

    if explicit_related_to:
        target = next((a for a in existing_assets if a.asset_id == explicit_related_to), None)
        if target is not None:
            if not draft.common.er_number and target.common.er_number:
                draft.common = draft.common.model_copy(
                    update={"er_number": target.common.er_number}
                )
            inferred = _infer_pair_edges(
                draft,
                target,
                canonical_master_id=masters_by_er.get(target.common.er_number or ""),
            )
            if inferred:
                for rel in inferred:
                    _add(rel)
            else:
                rel_type = "IMPLEMENTS" if draft.common.asset_type == "repo" else "REFERENCES"
                _add(
                    CandidateRelationship(
                        source_id=draft.asset_id,
                        relationship=rel_type,
                        target_id=target.asset_id,
                        confidence=0.95,
                        rationale=f"Explicitly linked at intake to {target.asset_id}",
                    )
                )

    for peer in existing_assets:
        if peer.asset_id == draft.asset_id:
            continue
        master_id = masters_by_er.get(peer.common.er_number or "")
        for rel in _infer_pair_edges(draft, peer, canonical_master_id=master_id):
            _add(rel)

    return proposed
