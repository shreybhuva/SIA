# Problem Framing Note — Sales Intelligence Agents (SIA)

> **Baseline POC Scope:** This framing treats the current workflow described in the brief—manual metadata entry by content managers, filename/folder-level search across four regional shared drives, and unlinked code repositories—as the baseline POC from which the enterprise design evolves.

## 1. Diagnosis: Root Causes vs. Symptoms

| Problem Area | Visible Symptoms | Structural Root Causes |
| --- | --- | --- |
| **Tagging & Curation** | Most assets are tagged poorly or not at all; manual curation falls behind as collateral grows. | **Cold-start manual friction:** Content managers must inspect long decks, dense PDFs, and code repositories to populate metadata from scratch, with no automated drafting, canonical taxonomy guidance, or confidence cues to prioritize review. |
| **Search & Discovery** | Sales reps miss relevant assets, reuse outdated versions, or rebuild collateral; restricted deals risk exposure. | **Surface-only indexing & unguided retrieval:** Search relies on messy folder paths (up to 9 levels deep) and opaque filenames (`final_v7_USE_THIS.pptx`, `scan_0042.pdf`), missing slide notes, scanned documents, and repository internals. Queries conflate semantic intent with metadata filters (`region`, `persona`, `purpose`, `er_number`), return duplicate regional versions, and lack access-level enforcement. |
| **Asset Lineage** | Reps finding a pitch deck cannot tell which case study, code accelerator, or newer version belongs with it. | **Siloed systems with no engagement graph:** Slides and PDFs sit in separate regional drives while accelerators live in code repositories, with no persistent engagement-level links (`ER#`, `CASE_STUDY_OF`, `IMPLEMENTS`, `VARIANT_OF`, `SUPERSEDES`). |

**What We Keep vs. What We Change:**
- **Keep:** The three-block metadata schema (`common`, `business_context`, `asset_specific`), existing source locations (`source_location`) as systems of record, human approval before publishing, and role/group access rules.
- **Change:** Blank-form manual entry → AI-assisted drafting with per-field confidence and human sign-off; folder/filename search → intent-and-filter-aware retrieval with deduplication and strict permission enforcement; disconnected files → persistent typed lineage and incremental asset ingestion.

## 2. Primary Metrics & Guardrail

| Scope | Metric | Target | Why It Matters |
| --- | --- | --- | --- |
| **Ingestion Copilot (Primary)** | **Reviewer Field Edit Rate** (% of drafted `business_context` & key `common` fields edited before approval) | **≤ 20%** *(≥ 80% normalized tag accuracy)* | Measures whether automated drafting converts blank-page authoring into fast human verification. |
| **Discovery Copilot (Primary)** | **nDCG@5** (graded relevance `0–3` across top 5 results) | **≥ 0.80** *(Recall@5 ≥ 0.85; 0 top-5 variant clones)* | Rewards ranking the current deck, case study, and code accelerator at the top instead of duplicate regional versions. |
| **System Guardrail** | **Permission Leak Rate** (% of queries returning unauthorized `client_confidential` assets) | **0% (strict zero)** | Enforced deterministically at retrieval time via user/group access rules, never left to prompt behavior. |

## 3. Riskiest Assumption & Prototype Test

- **Riskiest Assumption:** Automated ingestion can reliably infer accurate three-block business context, technical stack attributes, and cross-asset relationships from messy folder paths, speaker notes, scanned PDFs, and multi-language code repositories—keeping reviewer edits low and discovery quality high without leaking restricted assets or burying top results under regional variants.
- **How the Prototype Tests It:**
  1. Ingest the 46-asset starter corpus (21 decks, 22 PDFs including scanned files, and 3 code repositories) and evaluate drafted metadata accuracy and simulated edit rate against `gold/metadata/` and `gold/relationships.csv`, alongside latency and token cost per asset.
  2. Run the 25 labelled queries (`gold/queries.json`) as their assigned users to verify `nDCG@5`, top-5 asset variety, variant suppression, `no_match` content-gap detection (`Q18`), zero permission leaks (`Q05`/`Q06`), and incremental ingestion of newly added assets.

## 4. Explicitly Out of Scope (and Why)

1. **Live Drive / SharePoint / GitHub OAuth & Webhooks:** Crawling the local corpus while preserving canonical `source_location` identifiers validates incremental ingestion without enterprise OAuth setup overhead.
2. **Enterprise SSO / Directory Sync:** Replaced by `reference/users.csv` and `access_rules.txt` so access enforcement is real, deterministic, and auditable within the prototype.
3. **Autonomous Publishing Without Human Review:** Interactive ingestion requires content-manager approval before an asset becomes discoverable, preventing unverified LLM tags from reaching sales teams.
4. **Multilingual OCR / Translation Pipelines:** All starter corpus assets are English; multi-language extraction and cross-lingual retrieval are deferred beyond this prototype.
5. **In-App Slide / Document Rendering & Editing:** Users review structured metadata and match cards directly rather than building an embedded PPTX/PDF editor.
