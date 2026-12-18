"""Controlled taxonomy vocabularies, prompt guidance, and post-LLM normalization."""

from __future__ import annotations

import re

from sia.schemas import BusinessContext, CommonMetadata

CANONICAL_REGIONS = ["AMER", "EMEA", "APAC", "India", "Global"]

REGION_ALIASES: dict[str, str] = {
    "amer": "AMER",
    "americas": "AMER",
    "north america": "AMER",
    "us": "AMER",
    "usa": "AMER",
    "emea": "EMEA",
    "europe": "EMEA",
    "european": "EMEA",
    "uk": "EMEA",
    "apac": "APAC",
    "asia pacific": "APAC",
    "asia": "APAC",
    "india": "India",
    "in": "India",
    "global": "Global",
    "worldwide": "Global",
}

CANONICAL_ASSET_PURPOSES = [
    "Pitch",
    "Case study",
    "Accelerator",
    "Reference architecture",
    "Point of view",
    "Solution brief",
    "Capability overview",
    "Proposal",
]

PURPOSE_ALIASES: dict[str, str] = {
    "pitch": "Pitch",
    "pitch deck": "Pitch",
    "deck": "Pitch",
    "case study": "Case study",
    "case-study": "Case study",
    "case_study": "Case study",
    "customer story": "Case study",
    "accelerator": "Accelerator",
    "code accelerator": "Accelerator",
    "repo": "Accelerator",
    "reference architecture": "Reference architecture",
    "ref arch": "Reference architecture",
    "architecture": "Reference architecture",
    "point of view": "Point of view",
    "pov": "Point of view",
    "thought leadership": "Point of view",
    "outlook": "Point of view",
    "solution brief": "Solution brief",
    "brief": "Solution brief",
    "capability overview": "Capability overview",
    "capabilities": "Capability overview",
    "services overview": "Capability overview",
    "proposal": "Proposal",
    "workshop": "Proposal",
    "discovery workshop": "Proposal",
}

CANONICAL_SOLUTION_AREAS = [
    "Predictive Maintenance",
    "IoT Analytics",
    "Agentic Workflows",
    "Document Intelligence",
    "Conversational AI",
    "Copilots",
    "Lakehouse",
    "Forecasting",
    "Contact Center",
    "Cloud Migration",
    "Customer 360",
    "Personalisation",
    "Recommendation Systems",
    "Identity & Access",
    "Field Service",
    "Mobile Apps",
    "Control Tower",
    "Computer Vision",
    "Data Governance",
    "Fraud Detection",
    "Generative AI",
]

SOLUTION_ALIASES: dict[str, str] = {
    "personalization": "Personalisation",
    "contact centre": "Contact Center",
    "contact center": "Contact Center",
    "genai": "Generative AI",
    "gen ai": "Generative AI",
    "generative ai": "Generative AI",
    "iot": "IoT Analytics",
    "pdm": "Predictive Maintenance",
    "predictive maintenance": "Predictive Maintenance",
    "agentic ai": "Agentic Workflows",
    "agentic workflows": "Agentic Workflows",
    "document ai": "Document Intelligence",
    "document intelligence": "Document Intelligence",
    "copilot": "Copilots",
    "copilots": "Copilots",
    "field service": "Field Service",
    "mobile app": "Mobile Apps",
    "mobile apps": "Mobile Apps",
}

CANONICAL_PERSONAS = [
    "CIO",
    "CTO",
    "CDO",
    "CISO",
    "COO",
    "Head of Operations",
    "Head of Claims",
    "Head of Customer Experience",
    "Head of Supply Chain",
    "Plant Manager",
    "Line-of-Business Owner",
    "Head of Data Science",
]

INDUSTRY_TAXONOMY_EXAMPLES = [
    "Manufacturing",
    "Manufacturing > Automotive",
    "Manufacturing > Automotive > Connected Vehicles",
    "Manufacturing > Automotive > Electric Vehicles",
    "Manufacturing > Industrial Equipment > Smart Factory",
    "Financial Services > Banking > Retail Banking",
    "Financial Services > Insurance > P&C Insurance",
    "Financial Services > Insurance > Life Insurance",
    "Financial Services > Wealth Management",
    "Retail & CPG > Grocery",
    "Telecom & Media > Broadband & Fiber",
    "Telecom & Media > Mobile",
    "Healthcare & Life Sciences > Providers > Hospitals",
    "Transportation & Logistics > Freight & Logistics",
    "Energy, Resources & Utilities > Mining & Metals",
    "Cross-Industry",
]


def taxonomy_prompt_block() -> str:
    """Render preferred taxonomy values for injection into subagent system prompts."""
    return (
        "Preferred Controlled Vocabularies (use exact canonical labels where applicable, "
        "or introduce new specific labels in the same style if an unseen domain appears):\n"
        f"- Regions: {', '.join(CANONICAL_REGIONS)}\n"
        f"- Asset Purposes: {', '.join(CANONICAL_ASSET_PURPOSES)}\n"
        f"- Solution Areas: {', '.join(CANONICAL_SOLUTION_AREAS)}\n"
        f"- Personas: {', '.join(CANONICAL_PERSONAS)}\n"
        f"- Industry Hierarchy Format ('Broad > Sub > Niche', e.g.): "
        f"{', '.join(INDUSTRY_TAXONOMY_EXAMPLES)}"
    )


def normalize_region(value: str | None) -> str:
    """Normalize free-form regional strings to canonical SIA regions."""
    if not value:
        return "Global"
    key = value.strip().lower()
    if key in REGION_ALIASES:
        return REGION_ALIASES[key]
    for alias, canonical in REGION_ALIASES.items():
        if alias in key:
            return canonical
    return value.strip()


def normalize_asset_purpose(value: str | None) -> str:
    """Map free-form purpose labels to canonical `asset_purpose` values."""
    if not value:
        return "Pitch"
    key = value.strip().lower()
    if key in PURPOSE_ALIASES:
        return PURPOSE_ALIASES[key]
    for alias, canonical in PURPOSE_ALIASES.items():
        if alias in key:
            return canonical
    return value.strip().capitalize()


def normalize_solution_areas(values: list[str]) -> list[str]:
    """Normalize spelling/synonyms while preserving unique solution area order."""
    canonical_lookup = {s.lower(): s for s in CANONICAL_SOLUTION_AREAS}
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        cleaned = raw.strip()
        if not cleaned:
            continue
        low = cleaned.lower()
        mapped = SOLUTION_ALIASES.get(low) or canonical_lookup.get(low) or cleaned
        if mapped.lower() not in seen:
            seen.add(mapped.lower())
            out.append(mapped)
    return out


def normalize_personas(values: list[str]) -> list[str]:
    """Normalize persona casing against canonical executive/functional titles."""
    canonical_lookup = {p.lower(): p for p in CANONICAL_PERSONAS}
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        cleaned = raw.strip()
        if not cleaned:
            continue
        mapped = canonical_lookup.get(cleaned.lower(), cleaned)
        if mapped.lower() not in seen:
            seen.add(mapped.lower())
            out.append(mapped)
    return out


def normalize_er_number(value: str | None) -> str | None:
    """Normalize engagement reference strings into `ER-XXXX` form."""
    if not value:
        return None
    match = re.search(r"(ER)[-_ ]?(\d{3,6})", value.strip(), flags=re.IGNORECASE)
    if match:
        return f"ER-{match.group(2)}"
    return value.strip().upper() or None


def normalize_customer(value: str | None) -> str | None:
    """Standardize masked customer labels cleanly."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in {"none", "n/a", "null", "unknown"}:
        return None
    if cleaned.lower() in {"confidential", "anonymous", "redacted", "undisclosed"}:
        return "Confidential"
    return cleaned


def normalize_metadata(
    common: CommonMetadata,
    business: BusinessContext,
) -> tuple[CommonMetadata, BusinessContext]:
    """Return normalized copies of `common` and `business` blocks."""
    er_num = normalize_er_number(common.er_number)
    allowed_groups = list(dict.fromkeys(g.strip() for g in common.allowed_groups if g.strip()))
    if common.access_level == "client_confidential" and er_num and not allowed_groups:
        allowed_groups = [f"deal-team-{er_num}"]

    norm_common = common.model_copy(
        update={
            "er_number": er_num,
            "region": normalize_region(common.region),
            "allowed_groups": allowed_groups,
        }
    )
    norm_business = business.model_copy(
        update={
            "industry": [i.strip() for i in business.industry if i.strip()],
            "solution_area": normalize_solution_areas(business.solution_area),
            "persona": normalize_personas(business.persona),
            "asset_purpose": normalize_asset_purpose(business.asset_purpose),
            "customer": normalize_customer(business.customer),
            "technology": list(dict.fromkeys(t.strip() for t in business.technology if t.strip())),
        }
    )
    return norm_common, norm_business
