"""Natural-language query decomposition separating semantic intent from metadata filters."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

from sia.config import Settings
from sia.ingestion.taxonomy import (
    normalize_asset_purpose,
    normalize_er_number,
    normalize_personas,
    normalize_region,
    normalize_solution_areas,
)
from sia.llm.ports import ChatPort
from sia.llm.runner import AgentRunner, AgentSpec
from sia.observability.tracer import TraceRecorder
from sia.schemas import AssetType, QueryDecomposition, QueryFilters


class _DecomposerLLMOutput(BaseModel):
    semantic_intent: str
    lexical_terms: list[str] = Field(default_factory=list)
    industry: list[str] = Field(default_factory=list)
    solution_area: list[str] = Field(default_factory=list)
    persona: list[str] = Field(default_factory=list)
    region: list[str] = Field(default_factory=list)
    asset_purpose: list[str] = Field(default_factory=list)
    asset_type: list[AssetType] = Field(default_factory=list)
    technology: list[str] = Field(default_factory=list)
    er_number: str | None = None
    strict_purpose_only: bool = False
    include_variants_and_archived: bool = False

    @field_validator(
        "lexical_terms",
        "industry",
        "solution_area",
        "persona",
        "region",
        "asset_purpose",
        "technology",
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

    @field_validator("asset_type", mode="before")
    @classmethod
    def _coerce_asset_types(cls, value: Any) -> list[str]:
        if not value:
            return []
        items = [value] if isinstance(value, str) else list(value)
        valid = {"deck", "pdf", "repo"}
        return [str(v).strip().lower() for v in items if str(v).strip().lower() in valid]


_DECOMPOSER_PROMPT = """You decompose sales asset discovery queries into structured search signals.
Separate core `semantic_intent` and high-signal `lexical_terms` from metadata filters:
- `industry`: hierarchical form when inferable (e.g., "car maker" -> "Manufacturing > Automotive",
  "insurance" -> "Financial Services > Insurance",
  "retail bank" -> "Financial Services > Banking > Retail Banking",
  "government/public sector" -> "Public Sector > ...").
- `solution_area`: canonical areas (Predictive Maintenance, IoT Analytics, Agentic Workflows,
  Document Intelligence, Conversational AI, Copilots, Lakehouse, Forecasting, Contact Center,
  Cloud Migration, Customer 360, Personalisation, Field Service, Mobile Apps, Control Tower,
  Fraud Detection, Generative AI) or novel domain terms when unseen.
- `persona`: executive/target roles mentioned (CIO, CTO, CDO, CISO, COO, Head of Operations, etc.).
- `region`: normalize geo hints ("European" -> "EMEA", "North America"/"US" -> "AMER",
  "Asia Pacific" -> "APAC", "India" -> "India").
- `asset_purpose`: Pitch, Case study, Accelerator, Reference architecture, Point of view,
  Solution brief, Capability overview, Proposal.
- `strict_purpose_only`: true ONLY when the user explicitly excludes other asset types
  (e.g., "case studies only", "only reference architectures") or asks for an inventory of
  one specific asset type (e.g., "what accelerators do we have?"). Keep false for general
  meeting/demo/pitch requests where complementary case studies or code help.
- `er_number`: extract ER-XXXX if mentioned, and set `include_variants_and_archived=true` when
  asking for everything related to an ER# or archived/historical versions.
"""


def _deterministic_fallback(raw_query: str) -> QueryDecomposition:
    """Safe regex/keyword decomposition fallback when LLM parsing fails."""
    er_match = re.search(r"\bER-\d{3,6}\b", raw_query, flags=re.IGNORECASE)
    er_num = normalize_er_number(er_match.group(0)) if er_match else None
    low = raw_query.lower()

    regions: list[str] = []
    for clue, canonical in (
        ("european", "EMEA"),
        ("emea", "EMEA"),
        ("amer", "AMER"),
        ("us ", "AMER"),
        ("apac", "APAC"),
        ("india", "India"),
    ):
        if clue in low and canonical not in regions:
            regions.append(canonical)

    purposes: list[str] = []
    if "case stud" in low:
        purposes.append("Case study")
    if "accelerator" in low or "code we can reuse" in low:
        purposes.append("Accelerator")
    if "reference architecture" in low:
        purposes.append("Reference architecture")
    if "point of view" in low or "pov" in low:
        purposes.append("Point of view")
    if "pitch" in low:
        purposes.append("Pitch")

    strict_only = bool(
        re.search(
            r"\b(only|exclusively)\b|\bwhat\s+(?:code\s+)?(?:accelerators?|case studies|"
            r"reference architectures?|decks?)\s+do\s+we\s+have\b",
            low,
        )
    )
    hard = QueryFilters(
        er_number=er_num,
        asset_purpose=purposes if strict_only else [],
    )
    soft = QueryFilters(
        region=regions,
        asset_purpose=[] if strict_only else purposes,
    )
    tokens = [t for t in re.findall(r"[A-Za-z0-9_-]{3,}", raw_query)]
    return QueryDecomposition(
        raw_query=raw_query,
        semantic_intent=raw_query,
        lexical_terms=tokens[:12],
        soft_filters=soft,
        hard_filters=hard,
        include_variants_and_archived=bool(er_num or "archive" in low or "all versions" in low),
    )


def decompose_query(
    raw_query: str,
    *,
    chat_port: ChatPort,
    settings: Settings,
    tracer: TraceRecorder | None = None,
    trace_id: str = "",
) -> QueryDecomposition:
    """Decompose natural-language query into semantic intent plus soft/hard filters."""
    er_match = re.search(r"\bER-\d{3,6}\b", raw_query, flags=re.IGNORECASE)
    regex_er = normalize_er_number(er_match.group(0)) if er_match else None
    low = raw_query.lower()
    explicit_only = bool(
        re.search(
            r"\b(only|exclusively)\b|\bwhat\s+(?:code\s+)?(?:accelerators?|case studies|"
            r"reference architectures?|decks?)\s+do\s+we\s+have\b",
            low,
        )
    )
    explicit_archive = bool(regex_er or "archive" in low or "all versions" in low)

    spec = AgentSpec(
        name="QueryDecomposer",
        system_prompt=_DECOMPOSER_PROMPT,
        output_schema=_DecomposerLLMOutput,
        model=settings.chat_model,
        fallback_models=settings.chat_fallback_models,
        max_steps=1,
    )
    runner = AgentRunner(chat_port, tracer=tracer)
    try:
        out = runner.run(
            spec,
            user_prompt=f"Decompose this sales rep query:\n\n{raw_query}",
            trace_id=trace_id,
            flow="discovery",
            subject=raw_query[:80],
        )
    except Exception:
        return _deterministic_fallback(raw_query)

    er_num = regex_er or normalize_er_number(out.er_number)
    norm_regions = [normalize_region(r) for r in out.region if r.strip()]
    norm_purposes = [normalize_asset_purpose(p) for p in out.asset_purpose if p.strip()]
    norm_solutions = normalize_solution_areas(out.solution_area)
    norm_personas = normalize_personas(out.persona)

    # Only apply hard asset_purpose filtering when the query explicitly restricts format.
    use_hard_purpose = bool(norm_purposes and explicit_only)
    hard_filters = QueryFilters(
        er_number=er_num,
        asset_purpose=norm_purposes if use_hard_purpose else [],
    )
    soft_filters = QueryFilters(
        industry=out.industry,
        solution_area=norm_solutions,
        persona=norm_personas,
        region=norm_regions,
        asset_purpose=[] if use_hard_purpose else norm_purposes,
        asset_type=out.asset_type,
        technology=out.technology,
        er_number=er_num,
    )

    lexical = list(dict.fromkeys(out.lexical_terms))
    if er_num and er_num not in lexical:
        lexical.insert(0, er_num)

    return QueryDecomposition(
        raw_query=raw_query,
        semantic_intent=out.semantic_intent.strip() or raw_query,
        lexical_terms=lexical,
        soft_filters=soft_filters,
        hard_filters=hard_filters,
        include_variants_and_archived=bool(explicit_archive or out.include_variants_and_archived),
    )
