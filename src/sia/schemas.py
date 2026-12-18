"""Canonical Pydantic v2 schemas shared across ingestion, discovery, storage, and UI."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

AssetType = Literal["deck", "pdf", "repo"]
AccessLevel = Literal["public", "internal", "client_confidential"]
LifecycleStatus = Literal["current", "superseded"]
ReviewStatus = Literal["PENDING_REVIEW", "APPROVED", "REJECTED"]
RelationshipType = Literal[
    "VARIANT_OF",
    "DUPLICATE_OF",
    "SUPERSEDES",
    "REFERENCES",
    "CASE_STUDY_OF",
    "PRECEDES",
    "IMPLEMENTS",
]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(tz=UTC).isoformat()


class CommonMetadata(BaseModel):
    """Block 1: Common identity, lifecycle, and access-control metadata."""

    asset_id: str
    er_number: str | None = None
    title: str
    asset_type: AssetType
    file_name: str
    location: str
    local_path: str | None = None
    owner: str | None = None
    region: str = "Global"
    language: str = "en"
    created_date: str | None = None
    updated_date: str | None = None
    access_level: AccessLevel = "internal"
    allowed_groups: list[str] = Field(default_factory=list)
    status: LifecycleStatus = "current"
    superseded_by: str | None = None
    variant_of: str | None = None
    duplicate_of: str | None = None
    translation_of: str | None = None
    supersedes: str | None = None


class BusinessContext(BaseModel):
    """Block 2: Business context metadata extracted for discovery and curation."""

    industry: list[str] = Field(default_factory=list)
    solution_area: list[str] = Field(default_factory=list)
    persona: list[str] = Field(default_factory=list)
    asset_purpose: str = "Pitch"
    customer: str | None = None
    business_problem: str = ""
    outcomes: list[str] = Field(default_factory=list)
    technology: list[str] = Field(default_factory=list)


class DeckSpecific(BaseModel):
    """Block 3 (deck): Attributes specific to presentation slide decks."""

    slide_count: int = 0
    has_speaker_notes: bool = False
    version: str | None = None
    language: str = "en"


class PdfSpecific(BaseModel):
    """Block 3 (pdf): Attributes specific to PDF documents."""

    page_count: int = 0
    scanned: bool = False
    language: str = "en"


class RepoSpecific(BaseModel):
    """Block 3 (repo): Attributes specific to code repositories."""

    languages: list[str] = Field(default_factory=list)
    frameworks: list[str] = Field(default_factory=list)
    apis_called: list[str] = Field(default_factory=list)
    databases: list[str] = Field(default_factory=list)
    has_readme: bool = False
    deployable: str | None = None
    file_count: int = 0
    lines_of_code: int = 0


AssetSpecific = DeckSpecific | PdfSpecific | RepoSpecific | dict[str, Any]


class FieldAnnotation(BaseModel):
    """Per-field LLM confidence score and supporting source evidence."""

    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = ""


class CandidateRelationship(BaseModel):
    """Proposed typed relationship between two assets prior to human commit."""

    source_id: str
    relationship: RelationshipType
    target_id: str
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    rationale: str = ""
    accepted: bool = True


class AssetRelationship(BaseModel):
    """Committed typed directed relationship stored in the lineage graph."""

    source_id: str
    relationship: RelationshipType
    target_id: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    rationale: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class AssetRecord(BaseModel):
    """Full persisted asset record uniting the 3-block schema and review state."""

    asset_id: str
    common: CommonMetadata
    business_context: BusinessContext
    asset_specific: dict[str, Any] = Field(default_factory=dict)
    review_status: ReviewStatus = "PENDING_REVIEW"
    content_hash: str = ""
    compact_summary: str = ""
    approved_by: str | None = None
    approved_at: str | None = None


class IngestionDraft(BaseModel):
    """Draft produced by the Ingestion Copilot waiting for human review/approval."""

    asset_id: str
    common: CommonMetadata
    business_context: BusinessContext
    asset_specific: dict[str, Any] = Field(default_factory=dict)
    field_annotations: dict[str, FieldAnnotation] = Field(default_factory=dict)
    candidate_relationships: list[CandidateRelationship] = Field(default_factory=list)
    compact_summary: str = ""
    content_hash: str = ""
    review_status: ReviewStatus = "PENDING_REVIEW"
    trace_id: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class HumanReviewEdit(BaseModel):
    """Field-level edit diff logged when a reviewer modifies an ingestion draft."""

    edit_id: str
    asset_id: str
    field_path: str
    old_value: Any = None
    new_value: Any = None
    editor: str
    edited_at: str = Field(default_factory=utc_now_iso)


class IngestionBatchSummary(BaseModel):
    """Summary returned by batch/folder ingestion runs."""

    scanned_assets: int = 0
    skipped_unchanged: int = 0
    drafted: int = 0
    approved: int = 0
    failed: int = 0
    asset_ids: list[str] = Field(default_factory=list)
    errors: dict[str, str] = Field(default_factory=dict)


class UserContext(BaseModel):
    """Authenticated user context governing discovery RBAC and regional preference."""

    user_id: str
    name: str
    email: str = ""
    region: str = "Global"
    role: str = ""
    groups: list[str] = Field(default_factory=lambda: ["all-employees"])


class QueryFilters(BaseModel):
    """Structured metadata filters extracted from a natural-language query."""

    industry: list[str] = Field(default_factory=list)
    solution_area: list[str] = Field(default_factory=list)
    persona: list[str] = Field(default_factory=list)
    region: list[str] = Field(default_factory=list)
    asset_purpose: list[str] = Field(default_factory=list)
    asset_type: list[AssetType] = Field(default_factory=list)
    technology: list[str] = Field(default_factory=list)
    er_number: str | None = None


class QueryDecomposition(BaseModel):
    """Decomposed discovery query separating semantic intent from soft/hard filters."""

    raw_query: str
    semantic_intent: str
    lexical_terms: list[str] = Field(default_factory=list)
    soft_filters: QueryFilters = Field(default_factory=QueryFilters)
    hard_filters: QueryFilters = Field(default_factory=QueryFilters)
    include_variants_and_archived: bool = False


class RelatedAssetSummary(BaseModel):
    """ACL-safe summary of a linked asset displayed on discovery cards."""

    asset_id: str
    title: str
    asset_type: AssetType
    asset_purpose: str
    relationship: str
    direction: Literal["outgoing", "incoming", "same_er"]
    er_number: str | None = None
    status: LifecycleStatus = "current"
    access_level: AccessLevel = "internal"
    region: str = "Global"


class DiscoveryResultCard(BaseModel):
    """Single asset card returned to the sales rep with match reasons & lineage."""

    asset: AssetRecord
    score: float
    match_tier: Literal["strong", "partial"] = "strong"
    why_matched: list[str] = Field(default_factory=list)
    related_assets: list[RelatedAssetSummary] = Field(default_factory=list)
    collapsed_variants: list[RelatedAssetSummary] = Field(default_factory=list)


class DiscoveryResponse(BaseModel):
    """Complete Discovery Copilot response payload."""

    query: str
    user_id: str
    decomposition: QueryDecomposition
    results: list[DiscoveryResultCard] = Field(default_factory=list)
    no_match: bool = False
    message: str = ""
    total_accessible_candidates: int = 0
    trace_id: str = ""


class ContentGapRecord(BaseModel):
    """Logged query where the catalog lacked strong matching assets."""

    gap_id: str
    query: str
    user_id: str
    decomposed_filters: dict[str, Any] = Field(default_factory=dict)
    top_score: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)


class AgentTraceStep(BaseModel):
    """Observability event captured for each agent, tool, or retrieval step."""

    step_id: str
    trace_id: str
    flow: Literal["ingestion", "discovery", "eval"]
    subject: str
    step_name: str
    tool_or_model: str
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    actual_cost_usd: float = 0.0
    estimated_equivalent_cost_usd: float = 0.0
    status: Literal["ok", "fallback", "error", "skipped"] = "ok"
    fallback_from: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)
