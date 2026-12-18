"""Specialized subagents (Deck, Document, CodeRepo) and RepoBoundary resolver."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from sia.config import Settings
from sia.extractors.base import ExtractedSeed
from sia.extractors.pptx_extractor import make_slide_range_tool
from sia.extractors.repo_tools import make_repo_tools
from sia.ingestion.crawler import RepoBoundaryResult, heuristic_repo_roots
from sia.ingestion.taxonomy import normalize_metadata, taxonomy_prompt_block
from sia.llm.ports import ChatPort
from sia.llm.runner import AgentRunner, AgentSpec
from sia.observability.tracer import TraceRecorder
from sia.schemas import (
    AccessLevel,
    BusinessContext,
    CommonMetadata,
    FieldAnnotation,
    IngestionDraft,
    LifecycleStatus,
)


class SubagentMetadataOutput(BaseModel):
    """Structured metadata payload drafted by a Deck, Document, or CodeRepo subagent."""

    er_number: str | None = None
    title: str
    owner: str | None = None
    region: str = "Global"
    created_date: str | None = None
    updated_date: str | None = None
    access_level: AccessLevel = "internal"
    allowed_groups: list[str] = Field(default_factory=list)
    status: LifecycleStatus = "current"

    industry: list[str] = Field(default_factory=list)
    solution_area: list[str] = Field(default_factory=list)
    persona: list[str] = Field(default_factory=list)
    asset_purpose: str = "Pitch"
    customer: str | None = None
    business_problem: str = ""
    outcomes: list[str] = Field(default_factory=list)
    technology: list[str] = Field(default_factory=list)

    # Optional type-specific semantic attributes
    version: str | None = None
    frameworks: list[str] = Field(default_factory=list)
    apis_called: list[str] = Field(default_factory=list)
    databases: list[str] = Field(default_factory=list)
    deployable: str | None = None

    compact_summary: str = ""
    field_confidence: dict[str, float] = Field(default_factory=dict)
    field_evidence: dict[str, str] = Field(default_factory=dict)

    @field_validator(
        "allowed_groups",
        "industry",
        "solution_area",
        "persona",
        "outcomes",
        "technology",
        "frameworks",
        "apis_called",
        "databases",
        mode="before",
    )
    @classmethod
    def _coerce_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [v.strip() for v in value.split(",") if v.strip()]
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        return [str(value)]

    @field_validator("field_confidence", mode="before")
    @classmethod
    def _clamp_confidences(cls, value: Any) -> dict[str, float]:
        if not isinstance(value, dict):
            return {}
        out: dict[str, float] = {}
        for key, raw in value.items():
            try:
                num = float(raw)
                out[str(key)] = max(0.0, min(1.0, num))
            except (TypeError, ValueError):
                continue
        return out


_SHARED_GUIDELINES = """
Rules for drafting three-block metadata:
1. Ground every tag in the provided content, speaker notes, code, and path context.
2. If a client is anonymized (e.g., "a leading European manufacturer" or "a major bank"),
   set `customer` to "Confidential". If there is no customer (e.g., reference architecture,
   POV, or capability overview), set `customer` to null.
3. Access level rules (most reusable sales collateral is `internal`):
   - `public`: ONLY external-safe thought leadership / POVs, reference architectures,
     and solution briefs.
   - `client_confidential`: ONLY when the file path, slide header, or document text explicitly
     marks it restricted (e.g., `Restricted/`, `CONFIDENTIAL — deal team only`, or explicit
     deal-team access restrictions). A normal pursuit deck with a client name or anonymized
     `"Confidential"` customer is STILL `internal` unless marked restricted/deal-team-only.
     When `client_confidential`, set `allowed_groups` to `["deal-team-<ER_NUMBER>"]` when an
     ER number exists.
   - `internal`: All standard pursuit `Pitch` decks, `Proposal`/discovery decks, `Case study`
     PDFs, `Capability overview` decks, and `Accelerator` code repos.
4. Status rules: Set `status` to "superseded" ONLY if path/content explicitly indicates
   archived/obsolete/early draft (e.g., `archive/`, `z_archive/`,
   "early version before pilot", or a clearly superseded older edition).
   Do NOT mark an asset "superseded" solely because of its publication year. Otherwise set
   `"current"`.
5. Provide per-field `field_confidence` (0.0 to 1.0) and concise `field_evidence`
   snippets for key fields:
   `common.er_number`, `common.region`, `common.access_level`, `common.status`,
   `business_context.industry`, `business_context.solution_area`,
   `business_context.persona`, `business_context.asset_purpose`,
   `business_context.customer`, `business_context.technology`.
6. Write `compact_summary` (2-4 crisp sentences summarizing industry, problem,
   solution, outcomes, and stack) for semantic retrieval.
"""


def _build_deck_prompt() -> str:
    return (
        "You are DeckSubagent, a specialist in analyzing sales pitch decks and workshop slides.\n"
        "Pay close attention to `[Speaker Notes]`—they often reveal `ER-XXXX`, target executive "
        "personas, regional context, and whether the deck is an early workshop or archived draft.\n"
        "Infer `version` (e.g. 'v1', 'v2', 'v3') if visible in filename or slide 1.\n\n"
        f"{taxonomy_prompt_block()}\n\n{_SHARED_GUIDELINES}"
    )


def _build_document_prompt() -> str:
    return (
        "You are DocumentSubagent, a specialist in analyzing solution PDFs, case studies, "
        "reference architectures, POVs, and solution briefs (including scanned PDF pages).\n"
        "Extract concrete business problems, quantified outcomes/metrics, and technologies.\n\n"
        f"{taxonomy_prompt_block()}\n\n{_SHARED_GUIDELINES}"
    )


def _build_repo_prompt() -> str:
    return (
        "You are CodeRepoSubagent, a specialist in analyzing software accelerator repositories.\n"
        "You receive a deterministic repo dossier (file tree, README if present, manifests, LOC). "
        "If README is missing or incomplete, or to confirm frameworks, APIs called, databases, "
        "customer domain, or deployment mechanism, use `read_repo_file` and `search_in_repo` "
        "within your tool budget before emitting the final JSON.\n"
        "Set `asset_purpose` to 'Accelerator' unless clearly otherwise. Populate `frameworks`, "
        "`apis_called`, `databases`, and `deployable` accurately from code/configs.\n\n"
        f"{taxonomy_prompt_block()}\n\n{_SHARED_GUIDELINES}"
    )


def resolve_repo_boundaries_with_llm(
    *,
    subtree_root: Path,
    tree_skeleton: str,
    chat_port: ChatPort,
    settings: Settings,
    tracer: TraceRecorder | None = None,
    trace_id: str = "",
) -> list[str]:
    """Tier-3 Orchestrator call identifying repo root directories from a compact folder skeleton."""
    spec = AgentSpec(
        name="RepoBoundaryAgent",
        system_prompt=(
            "You inspect directory tree skeletons to identify software repository root folders.\n"
            "Rules:\n"
            "- Return POSIX paths relative to the shown root directory in `repo_roots`.\n"
            "- If the root directory itself is ONE multi-service or single repository "
            "(e.g., it has README.md or docker-compose.yml uniting backend/ and frontend/), "
            'return `["."]` instead of splitting subfolders.\n'
            "- If the root directory is a container holding multiple separate repositories, "
            "return each repository root folder relative path.\n"
            "- Ignore standalone .pptx/.pdf folders that are not code repositories."
        ),
        output_schema=RepoBoundaryResult,
        model=settings.chat_model,
        fallback_models=settings.chat_fallback_models,
        max_steps=1,
    )
    runner = AgentRunner(chat_port, tracer=tracer)
    try:
        result = runner.run(
            spec,
            user_prompt=(
                f"Identify all repository root directories in this folder tree:\n\n{tree_skeleton}"
            ),
            trace_id=trace_id,
            flow="ingestion",
            subject=subtree_root.name,
        )
        cleaned = [r.strip().strip("/") or "." for r in result.repo_roots if r.strip()]
        return cleaned or heuristic_repo_roots(subtree_root)
    except Exception:
        return heuristic_repo_roots(subtree_root)


def _merge_seed_and_output(
    *,
    asset_id: str,
    seed: ExtractedSeed,
    draft_out: SubagentMetadataOutput,
    user_hints: dict[str, str | None],
    trace_id: str,
) -> IngestionDraft:
    """Merge deterministic seed fields over LLM draft and normalize controlled vocabularies."""
    er_number = user_hints.get("er_number") or draft_out.er_number
    if not er_number:
        # Safe regex fallback when the LLM omits an explicit ER# present in extracted text.
        er_match = re.search(r"\bER-\d{3,6}\b", seed.compact_text, flags=re.IGNORECASE)
        if er_match:
            er_number = er_match.group(0).upper()

    access_level = user_hints.get("access_level") or draft_out.access_level
    owner = user_hints.get("owner") or draft_out.owner
    region = user_hints.get("region") or draft_out.region

    common = CommonMetadata(
        asset_id=asset_id,
        er_number=er_number,
        title=draft_out.title or seed.file_name,
        asset_type=seed.asset_type,
        file_name=seed.file_name,
        location=seed.source_location,
        local_path=seed.local_path,
        owner=owner,
        region=region,
        language=str(seed.deterministic_specific.get("language") or "en"),
        created_date=draft_out.created_date,
        updated_date=draft_out.updated_date,
        access_level=access_level,  # type: ignore[arg-type]
        allowed_groups=draft_out.allowed_groups,
        status=draft_out.status,
    )
    business = BusinessContext(
        industry=draft_out.industry,
        solution_area=draft_out.solution_area,
        persona=draft_out.persona,
        asset_purpose=draft_out.asset_purpose,
        customer=draft_out.customer,
        business_problem=draft_out.business_problem,
        outcomes=draft_out.outcomes,
        technology=draft_out.technology,
    )
    common, business = normalize_metadata(common, business)

    # Deterministic counts always overwrite LLM values.
    asset_specific: dict[str, Any] = dict(seed.deterministic_specific)
    if seed.asset_type == "deck":
        if draft_out.version:
            asset_specific["version"] = draft_out.version
    elif seed.asset_type == "repo":
        asset_specific["frameworks"] = draft_out.frameworks
        asset_specific["apis_called"] = draft_out.apis_called
        asset_specific["databases"] = draft_out.databases
        asset_specific["deployable"] = draft_out.deployable

    annotations: dict[str, FieldAnnotation] = {}
    tracked_fields = [
        "common.er_number",
        "common.region",
        "common.access_level",
        "common.status",
        "business_context.industry",
        "business_context.solution_area",
        "business_context.persona",
        "business_context.asset_purpose",
        "business_context.customer",
        "business_context.technology",
    ]
    for path in tracked_fields:
        short = path.split(".", 1)[1]
        conf = draft_out.field_confidence.get(path, draft_out.field_confidence.get(short, 0.72))
        evid = draft_out.field_evidence.get(
            path, draft_out.field_evidence.get(short, "Inferred from extracted content")
        )
        annotations[path] = FieldAnnotation(confidence=conf, evidence=evid)

    for det_key in seed.deterministic_specific:
        annotations[f"asset_specific.{det_key}"] = FieldAnnotation(
            confidence=1.0,
            evidence="Measured deterministically from source asset",
        )

    summary = draft_out.compact_summary.strip() or (
        f"{common.title}. {business.business_problem}".strip()
    )

    return IngestionDraft(
        asset_id=asset_id,
        common=common,
        business_context=business,
        asset_specific=asset_specific,
        field_annotations=annotations,
        compact_summary=summary,
        content_hash=seed.content_hash,
        review_status="PENDING_REVIEW",
        trace_id=trace_id,
    )


def draft_with_subagent(
    *,
    asset_id: str,
    seed: ExtractedSeed,
    chat_port: ChatPort,
    vision_port: ChatPort,
    settings: Settings,
    tracer: TraceRecorder | None = None,
    trace_id: str = "",
    user_hints: dict[str, str | None] | None = None,
) -> IngestionDraft:
    """Route `seed` to DeckSubagent, DocumentSubagent, or CodeRepoSubagent and build a draft."""
    hints = user_hints or {}
    hint_lines = [f"- {k}: {v}" for k, v in hints.items() if v]
    hint_block = (
        "\nUser-provided intake hints:\n" + "\n".join(hint_lines) + "\n" if hint_lines else ""
    )
    user_prompt = (
        f"Extract structured three-block metadata for this {seed.asset_type} asset.\n"
        f"{hint_block}\n"
        f"{seed.compact_text}"
    )

    if seed.asset_type == "deck":
        tools = [make_slide_range_tool(Path(seed.local_path))] if seed.truncated else []
        spec = AgentSpec(
            name="DeckSubagent",
            system_prompt=_build_deck_prompt(),
            output_schema=SubagentMetadataOutput,
            model=settings.chat_model,
            fallback_models=settings.chat_fallback_models,
            tools=tools,
            max_steps=settings.deck_agent_max_steps if tools else 1,
        )
        runner = AgentRunner(chat_port, tracer=tracer)
        out = runner.run(
            spec,
            user_prompt=user_prompt,
            trace_id=trace_id,
            flow="ingestion",
            subject=asset_id,
        )
    elif seed.asset_type == "pdf":
        is_scanned = bool(seed.deterministic_specific.get("scanned"))
        active_port = vision_port if (is_scanned and seed.attachments) else chat_port
        model_id = settings.vision_model if is_scanned else settings.chat_model
        fallbacks = settings.vision_fallback_models if is_scanned else settings.chat_fallback_models
        spec = AgentSpec(
            name="DocumentSubagent",
            system_prompt=_build_document_prompt(),
            output_schema=SubagentMetadataOutput,
            model=model_id,
            fallback_models=fallbacks,
            tools=[],
            max_steps=1,
        )
        runner = AgentRunner(active_port, tracer=tracer)
        out = runner.run(
            spec,
            user_prompt=user_prompt,
            attachments=seed.attachments,
            trace_id=trace_id,
            flow="ingestion",
            subject=asset_id,
        )
    elif seed.asset_type == "repo":
        spec = AgentSpec(
            name="CodeRepoSubagent",
            system_prompt=_build_repo_prompt(),
            output_schema=SubagentMetadataOutput,
            model=settings.chat_model,
            fallback_models=settings.chat_fallback_models,
            tools=make_repo_tools(Path(seed.local_path)),
            max_steps=settings.code_agent_max_steps,
        )
        runner = AgentRunner(chat_port, tracer=tracer)
        out = runner.run(
            spec,
            user_prompt=user_prompt,
            trace_id=trace_id,
            flow="ingestion",
            subject=asset_id,
        )
    else:
        raise ValueError(f"Unsupported asset_type: {seed.asset_type}")

    return _merge_seed_and_output(
        asset_id=asset_id,
        seed=seed,
        draft_out=out,
        user_hints=hints,
        trace_id=trace_id,
    )
