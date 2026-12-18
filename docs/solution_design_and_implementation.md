# Solution Design and Implementation — Sales Intelligence Agents (SIA)

**Role:** AI Product Engineer — Technical Challenge Submission  
**Repository:** `sia/` (`Python 3.15+`, `uv`, SQLite + FTS5 + NumPy, OpenRouter `:free` models, Streamlit UI)  
**Benchmark Snapshot:** [eval_report_v3.json](../eval_report_v3.json) (`data/sia_v3.db`), compared with earlier baselines [eval_report.json](../eval_report.json) and [eval_report_v2.json](../eval_report_v2.json)

---

## 1. Executive Summary

Sales Intelligence Agents (SIA) replaces brittle manual asset tagging and filename-only folder search with two decoupled, observability-instrumented AI copilots sharing one transactional store (`data/sia.db`):

1. **Ingestion Copilot (Write Path):** Crawls unknown or incremental folders using a **3-tier repository-root resolver**, routes each asset unit (`deck`, `pdf`, `repo`) to a specialized extraction + LLM subagent (`DeckSubagent`, `DocumentSubagent`, `CodeRepoSubagent`) capped for free-tier rate limits, enforces deterministic counts and controlled taxonomy normalization, proposes typed cross-asset lineage (`VARIANT_OF`, `SUPERSEDES`, `CASE_STUDY_OF`, `IMPLEMENTS`, `REFERENCES`), and holds every draft in `PENDING_REVIEW` until a content manager edits and approves it.
2. **Discovery Copilot (Read Path):** Enforces **pre-retrieval RBAC** over `APPROVED` assets (`public`, `internal`, `client_confidential`), separates natural-language intent from soft vs. hard metadata filters via a Query Decomposer, executes pre-filtered hybrid retrieval (**dense cosine similarity + SQLite FTS5 BM25 + hierarchical metadata/ER# scoring via RRF**) with 1-hop accessible lineage expansion, reranks with regional variant deduplication and asset-type variety mixing, and detects `no_match` content gaps cleanly.

Both copilots share strict architectural isolation:
- **Zero UI coupling:** All core logic lives under `src/sia/` with zero imports of `streamlit`, `fastapi`, or `starlette` (enforced by automated unit test), enabling a future FastAPI layer with zero core changes.
- **Provider & Cost Portability:** A 3-port boundary (`ChatPort`, `EmbedPort`, `RerankPort`) defaults to OpenRouter `:free` models behind a hard `paid_model = false` safety guardrail in [config.toml](../config.toml).

### Headline Benchmark Results (Latest Live `:free` Run — `eval_report_v3.json`)

| Dimension | Metric | Target | Baseline v1 | Error-Fixed v2 | Latest v3 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Ingestion** | Estimated Field Edit Rate | `<= 20%` | `10.05%` | **`6.52%`** | **`7.07%`** |
| **Ingestion** | Access-Level Accuracy | `100%` | `65.22%` | **`100.0%`** | **`100.0%`** |
| **Ingestion** | Asset-Purpose Accuracy | `>= 85%` | `97.83%` | `97.83%` | **`100.0%`** |
| **Lineage** | Relationship Recall / Precision | High | `0.8636` / `0.5429` | `0.9545` / `0.7778` | **`1.0000` / `0.9167`** |
| **Discovery** | `nDCG@5` (Primary) | `>= 0.80` | `0.8005` | **`0.9381`** | **`0.9271`** |
| **Discovery** | Top-5 Variety (distinct asset types/purposes) | Varied | `2.96` | `3.72` | **`3.80`** |
| **Guardrail** | Permission Leak Rate | **`0%` (strict)** | **`0`** | **`0`** | **`0`** |
| **Guardrail** | Top-5 Variant Duplicates | `0` | **`0`** | **`0`** | **`0`** |
| **Cost** | Live `:free` Spend (46 assets + 25 queries) | Free default | `$0.00` | `$0.00` | **`$0.00`** |

---

## 2. Problem Framing Note and POC Diagnosis

Full standalone reference: [Problem Framing Note](problem_framing_note.md).

### Baseline POC Scope
We treat the workflow described in the challenge brief—manual metadata entry by content managers, filename/folder-level search across four regional shared drives, and disconnected code repositories with no persistent engagement lineage—as the **baseline POC** from which the enterprise design evolves.

### Root Causes vs. Symptoms

| Problem Area | Visible Symptoms | Structural Root Causes |
| :--- | :--- | :--- |
| **Tagging & Curation** | Most assets are poorly tagged or untagged; curation lags behind new pursuits. | **Cold-start manual friction:** Content managers must inspect 30+ slide decks, dense/scanned PDFs, and multi-language codebases manually without automated drafting, controlled taxonomy guidance, or confidence cues. |
| **Search & Discovery** | Reps miss relevant collateral, reuse superseded versions, or risk exposing confidential material. | **Surface-only indexing & unguided retrieval:** Search relies on paths up to 9 folders deep and opaque filenames (`final_v7_USE_THIS.pptx`, `scan_0042.pdf`), ignores speaker notes/code internals, conflates intent with filters, duplicates regional variants, and lacks group-level ACL filtering. |
| **Asset Lineage** | Finding a pitch deck does not reveal the companion case study, newer version, or code accelerator. | **Siloed systems with no engagement graph:** Slides/PDFs sit in regional drives while accelerators sit in code repositories with no persistent typed graph (`ER#`, `CASE_STUDY_OF`, `IMPLEMENTS`, `VARIANT_OF`, `SUPERSEDES`). |

### What We Keep vs. What We Change
- **Keep:** The three-block metadata schema (`common`, `business_context`, `asset_specific`), canonical source paths (`source_location`) as systems of record, mandatory human review before publication, and group-based RBAC access rules (`access_rules.txt`).
- **Change:** Blank-form manual entry → AI-assisted drafting with per-field confidence and evidence snippets; filename/folder search → ACL-pre-filtered hybrid search with soft/hard decomposition and regional deduplication; unlinked files → typed cross-asset lineage + `content_hash`-gated incremental ingestion.

### Primary Metrics, Targets, and Riskiest Assumption

| Role | Metric | Target | Prototype Validation Test |
| :--- | :--- | :---: | :--- |
| **Ingestion Primary** | Reviewer Field Edit Rate | **`<= 20%`** *(>= 80% normalized accuracy)* | Draft all 46 corpus assets (`21` decks, `22` PDFs, `3` repos) and benchmark against `gold/metadata/` and `gold/relationships.csv` via `sia eval`. |
| **Discovery Primary** | `nDCG@5` | **`>= 0.80`** *(Recall@5 >= 0.85, 0 variant clones)* | Execute all 25 labelled queries (`gold/queries.json`) under assigned users `U01`–`U07`, verifying ranking, `no_match` (`Q18`), and ACL parity (`Q05` vs. `Q06`). |
| **System Guardrail** | Permission Leak Rate | **`0%` (strict zero)** | Assert zero unauthorized `client_confidential` records ever appear in candidate pools, top-5 cards, or hydrated `related_assets`. |

- **Riskiest Assumption:** Small open-weight/free multimodal and reasoning models can extract reliable 3-block business context, technical stack details, and cross-asset relationships from noisy folder trees, speaker notes, scanned PDFs, and README-less repositories while keeping human edits below 20% and permission leaks strictly at zero.
- **Explicitly Out of Scope (and Why):** Live Google Drive/SharePoint/GitHub OAuth webhooks (simulated cleanly via canonical `source_location` + incremental hash); enterprise IdP/SCIM sync (replaced by deterministic `users.csv` + `access_rules.txt`); autonomous unreviewed publishing (blocked by `PENDING_REVIEW`); non-English OCR/translation pipelines (starter corpus is English); embedded PPTX/PDF binary editing inside the web UI.

---

## 3. Solution Architecture

Comprehensive architecture overview & trade-offs: [System Architecture](architecture.md).

### Core Design Principles
1. **Write Path / Read Path Separation:** Newly ingested assets land as `PENDING_REVIEW` drafts (`ingest_asset` / `ingest_folder`) and remain completely invisible to Discovery (`filter_accessible_assets` checks `review_status == "APPROVED"` first) until explicitly approved by a human reviewer (or `--auto-approve` for offline evaluation).
2. **UI & Framework Independence:** Core packages (`extractors/`, `llm/`, `store/`, `ingestion/`, `discovery/`, `observability/`) contain pure Python services accepting/returning typed Pydantic v2 DTOs (`schemas.py`). Both `src/sia/cli.py` and `src/sia/ui/` call the exact same `IngestionService` and `DiscoveryService` APIs; `tests/test_foundation.py` asserts zero `streamlit`/`fastapi`/`starlette` imports anywhere in core.
3. **Minimal Deterministic Code + Bounded Tool Use:** Deterministic code executes only mechanical invariants (SHA-256 `content_hash`, slide/page/LOC counting, schema coercion, RBAC intersection, RRF fusion, atomic SQLite commits). Semantic interpretation of opaque folders, speaker notes, scanned documents, and codebases is delegated to bounded LLM subagents.

### End-to-End Architecture Diagram (Ingestion Write Path & Discovery Read Path)

```mermaid
flowchart TB
    subgraph WRITE["Ingestion Copilot (Write Path)"]
        direction TB
        W_IN["Intake: Single Asset / URL or Unknown Folder"] --> W_HASH["Incremental Gate: content_hash Check vs. Store"]
        W_HASH -->|"Unchanged & APPROVED"| W_SKIP["Skip (0 LLM Calls)"]
        W_HASH -->|"New or Modified"| W_CRAWL["3-Tier Repo-Root Resolver (.git / Manifest Subtree / 1 Tree LLM Call)"]
        W_CRAWL --> W_SUB["Specialized Subagents: DeckSubagent | DocumentSubagent (Text or Vision) | CodeRepoSubagent (<= 3 tool steps)"]
        W_SUB --> W_MERGE["Deterministic Stat Override + Taxonomy Normalizer + Lineage Proposer"]
        W_MERGE --> W_DRAFT[("SQLite: PENDING_REVIEW Draft + Candidate Edges")]
        W_DRAFT --> W_REV["Human Review Form (Confidence Flags + Field Edit Diffs)"]
        W_REV -->|"Approve"| W_COMMIT["Atomic SQLite Transaction: APPROVED + FTS5 + Float32 Vector + Lineage Graph"]
    end

    STORE[("Shared Persistent AssetStore: SQLite WAL (assets, review_edits, assets_fts, embeddings, relationships, content_gaps, traces)")]

    W_COMMIT --> STORE
    STORE --> R_ACL

    subgraph READ["Discovery Copilot (Read Path)"]
        direction TB
        R_Q["NL Query + UserContext (user_id, region, groups)"] --> R_ACL["Stage 1: Deterministic Pre-Retrieval RBAC Filter (APPROVED + access_rules.txt)"]
        R_ACL --> R_DEC["Stage 2: QueryDecomposer (Intent vs. Soft/Hard Filters + Regex Guard)"]
        R_DEC --> R_HYB["Stage 3: Hybrid RRF (NumPy Cosine Vector + FTS5 BM25 + Metadata/ER#) + 1-Hop Accessible Lineage Expansion"]
        R_HYB --> R_RR["Stage 4: RerankPort (Semantic Rerank + Superseded Suppression + Regional Variant Collapse + Top-K Variety Mixer)"]
        R_RR --> R_GAP{"Stage 5: Below Match / Domain Threshold?"}
        R_GAP -->|"Match"| R_CARDS["Hydrate Cards: Why Matched + ACL-Checked Lineage"]
        R_GAP -->|"No Match"| R_LOG["Log content_gaps + Return Labeled Partial Matches"]
    end

    W_SUB -.-> TRACE[("traces table: model, fallback, latency_ms, tokens, est_cost")]
    W_COMMIT -.-> TRACE
    R_DEC -.-> TRACE
    R_RR -.-> TRACE
```

### Provider Modularity & Configuration (`llm/ports.py` + `config.toml`)
- **Three-Port Contract (`src/sia/llm/ports.py`):** All orchestration and retrieval depend exclusively on three Python `Protocol` interfaces:
  - `ChatPort.complete(messages, model, fallback_models, tools, json_mode, temperature)` with provider-neutral `Attachment` DTOs (`pdf` or `image`).
  - `EmbedPort.embed(texts)` exposing `model_id` alongside normalized float vectors.
  - `RerankPort.rerank(query, documents, top_n)` returning relevance scores.
- **Externalized Config & Safety Guardrails (`config.toml` + `src/sia/config.py`):** Settings load via stdlib `tomllib` with deterministic override precedence (`CLI flags / kwargs > env vars > .env > config.toml`). When `paid_model = false`, `llm/factory.py` rejects any non-`:free` model ID or paid provider before making an HTTP request.
- **Resilient Adapters (`src/sia/llm/openrouter.py`):** Pure `httpx` HTTP adapters implement OpenRouter `/chat/completions`, `/embeddings`, and `/rerank` endpoints (plus direct OpenAI compatibility and `--provider mock` offline stubs) with exponential backoff on HTTP `408/429/5xx`, automatic fallback chains, raw PDF vs. `pdftoppm` PNG image fallback for scanned PDFs, and automatic `LocalFallbackRerankAdapter` if the rerank endpoint fails.
- **Architectural Justification (HTTP Ports + Lightweight Runner + SQLite):** Choosing a 291-line custom `AgentRunner` and SQLite (`WAL` + FTS5 + NumPy BLOBs) over heavy orchestration frameworks or external C++/Rust vector servers avoided Python 3.15 native extension incompatibilities, allowed step-level repair retries tailored to `:free` JSON quirks, and kept asset writes, FTS5 updates, vector commits, and lineage edges inside single ACID SQLite transactions.

---

## 4. Agent Design and Prompt Engineering

### 4.1 Three-Tier Repo-Root Resolution (`ingestion/crawler.py`)
Hardcoding folder checks like `corpus/repos/` fails on unseen evaluation directories, whereas splitting on every `requirements.txt` or `package.json` wrongly fractures multi-service monorepos (e.g., `telematics-pdm-accelerator` houses root `docker-compose.yml` + `README.md` alongside `ingestion/requirements.txt` and `dashboard/package.json` with no `.git` directory). SIA solves unknown crawls cleanly in three tiers:
1. **Tier 1 (Deterministic fast path, `0` LLM calls):** Any directory with `.git/` is an authoritative repository root (crawler stops descending); subtrees containing only `.pptx`/`.pdf` files queue file-by-file.
2. **Tier 2 (Code subtree grouping):** Outside `.git/`, any subtree containing code extensions or manifests (`.py`, `.dart`, `.js`, `.ts`, `pyproject.toml`, `requirements.txt`, `package.json`, `pubspec.yaml`, `docker-compose.yml`, `Dockerfile`) stops per-file traversal and emits a compact tree skeleton (`render_tree_skeleton`, depth `<= 4`, filenames only, no contents).
3. **Tier 3 (1 Orchestrator LLM boundary call):** `RepoBoundaryAgent` classifies exact `repo_roots` inside that tree skeleton (`1` LLM call per batch crawl, with deterministic `heuristic_repo_roots` fallback). Documents outside `repo_roots` remain standalone assets; documents inside a `repo_root` belong to that repo.

### 4.2 Orchestrator & Three Specialized Asset Subagents (`ingestion/workers.py`, `extractors/`)
- **`DeckSubagent` (`max_steps = 2`, normally `1` call):** Receives compact extracted slide headers, body text, tables, chart series titles, and `[Speaker Notes]` (`notesSlide`) up to `compact_max_chars = 14000`, plus `source_location`. Speaker notes are emphasized explicitly in the system prompt because engagement IDs (`ER-XXXX`), target executive personas, regional disclaimers, and version clues frequently appear only there.
- **`DocumentSubagent` (`max_steps = 2`, `1` call):** Runs `pypdf` first and cross-checks with `pdftotext` when extracted density falls below `scanned_chars_per_page_threshold = 50.0` chars/page. Text-rich PDFs go through `chat_port`; image-only PDFs (e.g., `scan_0042.pdf`) set `scanned = True` deterministically and pass raw PDF `Attachment` payloads (automatically converting up to `pdf_render_max_pages = 5` pages via `pdftoppm` to PNGs if the model rejects raw PDFs) to `vision_port`.
- **`CodeRepoSubagent` (`code_agent_max_steps = 3`):** Receives a deterministic seed dossier (directory tree, priority files `README.md` / `docker-compose.yml` / manifests capped at `repo_seed_max_chars = 12000`, plus exact `file_count`, `lines_of_code`, and extension-weighted `languages`) along with two sandboxed read-only tools (`read_repo_file` capped at 400 lines/call with path-traversal protection, and `search_in_repo`). README-rich repos resolve cleanly; README-less repos (e.g., `fs-mobile-app`) inspect key files (`lib/main.dart`, API clients) within the 3-step cap.

### 4.3 Prompt Engineering & Bounded Execution Techniques (`llm/runner.py`)
1. **Free-Tier JSON & Tool Resilience:** `AgentRunner` handles three common failure modes of `:free` models without crashing batches:
   - Stripping prose/markdown fences around JSON outputs (`extract_json_payload`).
   - Recovering plain-text `{"tool_call": {"name": ..., "arguments": ...}}` emissions (`_parse_text_tool_call`) when a model skips native OpenAI `tool_calls`.
   - Issuing a **1-shot Pydantic validation repair turn** sending exact `ValidationError` diagnostics if schema validation fails on the first structured response.
2. **Coercion Validators Without Data Leakage:** Pydantic `before` validators coerce string-encoded lists or scalar strings returned by small models, while `taxonomy.py` normalizes aliases (`"European"` → `"EMEA"`, `"case study"` → `"Case study"`, `ER2041` → `ER-2041`) and preserves unseen industry/solution labels for generalization beyond the starter corpus.
3. **Confident vs. Over-Restricted ACL Prompts:** Early error analysis showed models tagging every customer-named deck or `"Confidential"` client anonymization as `client_confidential`. Updating `_SHARED_GUIDELINES` Rule 3 cleanly separated anonymization (`customer = "Confidential"` in `internal` pursuit collateral) from explicit restriction markers (`Restricted/`, `"CONFIDENTIAL — deal team only"`), lifting `access_level_accuracy` from `65.22%` to **`100.0%`**.
4. **Hard Technical Count Overwrites:** Deterministic extractors always overwrite `slide_count`, `page_count`, `has_speaker_notes`, `scanned`, `file_count`, `lines_of_code`, `has_readme`, and extracted `languages`, preventing numeric hallucinations.

### 4.4 Cross-Asset Lineage & Discovery Prompt Design (`ingestion/lineage.py`, `discovery/`)
- **Cross-Asset Lineage Proposer (`lineage.py`):** Evaluates newly ingested drafts against all stored catalog peers using a combination of deterministic and semantic signals:
  - Canonical master deck election per `ER#` (deprioritizing regional editions matched by boundary regex `(?:^|[\s_\-(])(amer|apac|emea|india)(?:[\s_\-).]|$)` and prioritizing `Final/` paths).
  - Customer matching filtered by `CUSTOMER_GENERIC_TOKENS` (`"bank"`, `"holdings"`, `"partners"`, `"industries"`, `"capital"`, `"insurance"`, `"telecom"`, `"retail"`, `"manufacturing"`, `"group"`, `"global"`) + token Jaccard overlap (`>= 0.35` summary, `>= 0.65` title stem).
  - Typed relationship synthesis: `VARIANT_OF`, `SUPERSEDES` (older versions / drafts / archive paths relative to current master), `CASE_STUDY_OF`, `IMPLEMENTS`, `REFERENCES`, and explicit `--related-to` / `PRECEDES` intake hints.
- **Query Decomposer (`discovery/decomposer.py`):** Separates `semantic_intent` and `lexical_terms` from `soft_filters` vs. `hard_filters`. Generalizes unseen domains rather than locking to starter-pack phrases, uses a regex guard to trigger `strict_purpose_only = True` only on explicit exclusion/inventory queries (`only`, `exclusively`, `what accelerators/case studies/reference architectures/decks do we have`), and maps `ER-XXXX` queries automatically to `include_variants_and_archived = True` so engagement lineage queries (`Q21`) surface the complete family.

---

## 5. Data Model

### 5.1 Three-Block Metadata Schema & Operational Extensions (`src/sia/schemas.py`)

Every asset adheres strictly to the challenge's three-block metadata specification while separating operational workflow state cleanly from semantic tags:

| Block / Table | Key Fields | Justified Extension & Why |
| :--- | :--- | :--- |
| **`CommonMetadata`** | `asset_id`, `er_number`, `title`, `asset_type` (`deck \| pdf \| repo`), `file_name`, `location` (`source_location`), `local_path`, `owner`, `region`, `language`, `created_date`, `updated_date`, `access_level` (`public \| internal \| client_confidential`), `allowed_groups`, `status` (`current \| superseded`), `superseded_by`, `variant_of`, `duplicate_of`, `translation_of`, `supersedes` | Preserves 100% parity with `gold/metadata/*.json` while adding bidirectional lifecycle links (`supersedes`) so approving a newer deck automatically updates its superseded predecessor's status. |
| **`BusinessContext`** | `industry` (`list[str]`, hierarchical `Parent > Sub`), `solution_area` (`list[str]`), `persona` (`list[str]`), `asset_purpose`, `customer` (`"Confidential"` or `null`), `business_problem`, `outcomes` (`list[str]`), `technology` (`list[str]`) | Multi-label `industry`/`solution_area`/`persona` lists allow cross-industry capability decks (`SIA-A043`) and pitch+tech repos to satisfy multi-facet queries without lossy single-tag bottlenecks. |
| **`AssetSpecific`** | **`DeckSpecific`:** `slide_count`, `has_speaker_notes`, `version`, `language`<br>**`PdfSpecific`:** `page_count`, `scanned`, `language`<br>**`RepoSpecific`:** `languages`, `frameworks`, `apis_called`, `databases`, `has_readme`, `deployable`, `file_count`, `lines_of_code` | Enforces exact deterministic counters (`slide_count`, `page_count`, `scanned`, `file_count`, `lines_of_code`) while allowing LLM inference on semantic fields (`apis_called`, `deployable`, `version`). |
| **Operational State & Governance** | `review_status` (`PENDING_REVIEW \| APPROVED \| REJECTED`), `content_hash`, `compact_summary`, `approved_by`, `approved_at`, `field_annotations` (`FieldAnnotation{confidence, evidence}`), `candidate_relationships` (`CandidateRelationship`) | Enables idempotent incremental ingestion (`content_hash`), write/read isolation (`review_status`), confidence-guided human review triage (`< 0.75`), and audit provenance without polluting discovery tags. |

### 5.2 SQLite Relational, Full-Text, Vector & Telemetry Tables (`src/sia/store/`)

All persistence lives in a single ACID SQLite database (`PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;`):

| Table / Index | Purpose & Key Columns | Design Rationale |
| :--- | :--- | :--- |
| **`assets`** | Master catalog keyed by `asset_id` (`SIA-0001`, ...), unique `source_location`, indexed `review_status` & `er_number`, `content_hash`, JSON blocks for 3-block metadata, `field_annotations_json`, `candidate_relationships_json`. | Fast SQL filtering on operational columns (`review_status`, `er_number`, `access_level`) with schema-validated JSON payload hydration. |
| **`assets_fts`** *(FTS5)* | Virtual table indexing `asset_id (UNINDEXED)`, `er_number`, `title`, `industry`, `solution_area`, `persona`, `asset_purpose`, `customer`, `business_problem`, `outcomes`, `technology`, `compact_summary`. | Lexical BM25 retrieval pre-filtered via `allowed_ids` (`rowid` join) with sanitized phrase quoting (`sanitize_fts_query`) so hyphenated `ER-2041` tokens never break FTS5 syntax. |
| **`embeddings`** | `(asset_id PK, model_id, dimensions, vector_blob, updated_at)` storing L2-normalized `float32` vectors (`4096` dims with `nvidia/nemotron-3.5-embed-8b:free`). | Recording `(model_id, dimensions)` prevents silent cross-model cosine corruption and powers `sia reindex-embeddings`; NumPy dot-product executes exact kNN inside the RBAC-permitted ID slice. |
| **`relationships`** | Directed graph `(source_id, relationship, target_id)` PK with `confidence`, `rationale`, `created_at` and bidirectional indexes. | Supports exact 1-hop accessible neighbor expansion and BFS connected-component clustering (`get_variant_cluster_ids`) for regional variant collapsing. |
| **`review_edits`** | `HumanReviewEdit` log (`edit_id`, `asset_id`, `field_path`, `old_value_json`, `new_value_json`, `editor`, `edited_at`). | Audits every human edit at commit time, feeding offline accuracy monitoring and reviewer feedback loops. |
| **`content_gaps`** | `ContentGapRecord` log (`gap_id`, `query`, `user_id`, `decomposed_filters_json`, `top_score`, `created_at`). | Captures unmet demand from `no_match` discovery queries for content-management backlog prioritization. |
| **`traces`** | Step telemetry (`step_id`, `trace_id`, `flow`, `subject`, `step_name`, `tool_or_model`, `latency_ms`, `prompt_tokens`, `completion_tokens`, `actual_cost_usd`, `estimated_equivalent_cost_usd`, `status`, `fallback_from`, `details_json`, `created_at`). | Tracks latency, model usage, retry fallbacks, actual `$0.00` `:free` spend, and commercial cost projections across ingestion and discovery runs. |

---

## 6. Evaluation Results and Error Analysis

### 6.1 Benchmark Harness (`src/sia/eval/evaluator.py`)
`sia eval` scores any ingested SQLite store against `SIA_Starter_Pack/gold/` (`metadata/*.json`, `relationships.csv`, `queries.json`). To prevent leakage during development or live review, runtime modules (`extractors/`, `ingestion/`, `discovery/`, `store/`, `llm/`, `ui/`) never import `eval/` or touch `gold/`, which is verified in automated unit tests (`pytest`).

### 6.2 Three-Iteration Live OpenRouter Evaluation (`v1` → `v2` → `v3`)

| Benchmark Area | Metric | v1 Baseline | v2 Error-Fixed | v3 Post-Generalization |
| :--- | :--- | :---: | :---: | :---: |
| **Catalog** | Matched Assets | `46 / 46` | `46 / 46` | `46 / 46` |
| **Tagging** | `industry_prefix_accuracy` | `0.9609` | `0.9391` | `0.9391` |
| **Tagging** | `solution_area_f1` | `0.8204` | `0.8181` | `0.8016` |
| **Tagging** | `persona_f1` | `0.7609` | `0.7399` | `0.7152` |
| **Tagging** | `asset_purpose_accuracy` | `0.9783` | `0.9783` | **`1.0000`** |
| **Tagging** | `er_number_accuracy` | `0.9565` | `0.9565` | `0.9565` |
| **Tagging** | `region_accuracy` | `0.8913` | `0.8696` | `0.8478` |
| **Tagging** | `access_level_accuracy` | `0.6522` | **`1.0000`** | **`1.0000`** |
| **Tagging** | `status_accuracy` | `0.9783` | **`1.0000`** | `0.9783` |
| **Tagging** | `estimated_field_edit_rate` *(<= 0.20)* | `0.1005` | **`0.0652`** | **`0.0707`** |
| **Lineage** | Predicted / Gold / TP Edges | `35` / `22` / `19` | `27` / `22` / `21` | `24` / `22` / **`22`** |
| **Lineage** | Precision / Recall | `0.5429` / `0.8636` | `0.7778` / `0.9545` | **`0.9167` / `1.0000`** |
| **Discovery** | `mean_recall_at_5` | `0.7104` | **`0.9417`** | `0.8583` |
| **Discovery** | `mean_ndcg_at_5` *(>= 0.80)* | `0.8005` | **`0.9381`** | **`0.9271`** |
| **Discovery** | `mean_top5_variety` | `2.96` | `3.72` | **`3.80`** |
| **Discovery** | `queries_with_variant_duplicates` | `0` | **`0`** | **`0`** |
| **Discovery** | `total_permission_leaks` *(strict 0)* | `0` | **`0`** | **`0`** |
| **Discovery** | `no_match_accuracy` | `1.0` | **`1.0`** | **`1.0`** |

### 6.3 Root-Cause Error Analysis Across Runs

1. **v1 → v2 Diagnosis & Fixes (Big Gains in ACL, Lineage Precision, and Retrieval)**
   - **Problem 1 (`access_level` = `0.6522`):** The LLM treated client-anonymized decks (`customer = "Confidential"`) as `client_confidential`, hiding `internal` decks from normal reps. Clarifying in `_SHARED_GUIDELINES` that normal/anonymized pursuit collateral stays `internal` unless explicitly marked restricted (`Restricted/` or deal-team restriction) pushed `access_level_accuracy` to **`1.0000`**.
   - **Problem 2 (Over-hard `strict_purpose_only`):** Setting hard `asset_purpose` filters on broad discovery queries collapsed Top-5 variety to `1` on 6 queries (`mean_recall_at_5 = 0.7104`). Restricting hard purpose filters strictly to explicit exclusion/inventory requests raised `mean_recall_at_5` to **`0.9417`** and `mean_ndcg_at_5` to **`0.9381`**.
   - **Problem 3 (Lineage Stopwords & Variant Anchor):** Matching shared customer token `"bank"` falsely linked Aurum Bank vs. Meridian Bank (`precision = 0.5429`), while `VARIANT_OF` edges needed canonical master selection. Adding `CUSTOMER_GENERIC_TOKENS` + master election raised lineage recall to `0.9545` and precision to `0.7778`.
2. **v2 → v3 Generalization & Regex Improvements (Perfect Lineage & Zero Hard Failures)**
   - Replacing dataset-specific prompt examples and adding boundary-safe regional regex `(?:^|[\s_\-(])(amer|apac|emea|india)(?:[\s_\-).]|$)` + expanded corporate stopwords eliminated the last missed edge (`Connected Vehicle Telematics APAC.pptx` → `VARIANT_OF`), taking **lineage to `1.0000` recall (`22/22` TP) and `0.9167` precision**, **`asset_purpose_accuracy` to `1.0000`**, and **`mean_top5_variety` to `3.80`** with zero hard model errors (`1` automatic fallback out of `163` steps).
3. **v3 Residual Error Analysis (Why `mean_recall_at_5` Dipped to `0.8583` While `nDCG@5` Stayed `0.9271`)**
   - **Primary Driver (3 of 6 changed queries — `Q12`, `Q15`, `Q24`):** When `"2024/2025"` year caveats were removed from `_SHARED_GUIDELINES` during generalization polish, `SIA-A043` (`Data and AI capabilities.pptx`) was flipped by Slide 1's speaker note (*"Generic capability deck. Superseded sections may be updated in the 2025 edition."*) to `status="superseded"` (`superseded_by=None`) and dropped its Slide 4 industry tags. Because `rerank_and_diversify` strips `superseded` assets whenever `current` alternatives exist, `SIA-A043` (grade `1`) vanished from all three queries. *(Fix candidate: explicitly distinguish conditional forward-looking section updates from whole-asset obsolescence without referencing any year.)*
   - **Tail Grade-`1` Variance (`Q02`, `Q05`, `Q20`):** Top-ranked grade-`3` hits remained rock solid (holding `mean_ndcg_at_5` at `0.9271`), while slot 4–5 grade-`1` items shifted: `Q02` mixed `SIA-A045`/`SIA-A037` into ranks 4–5 (raising `top5_distinct_types` `2` → `3`); `Q05` (*"...for a bank"*) surfaced 5 Financial Services assets (`SIA-A012`, `SIA-A011`, `SIA-A014`, `SIA-A042`, `SIA-A036`), displacing grade-`1` hospital asset `SIA-A023`; and `Q20` swapped grade-`1` solution brief `SIA-A044` for agentic architecture `SIA-A036`.

---

## 7. Scale and Cost

All measurements below come directly from the SQLite `traces` table persisted during the `data/sia_v3.db` live OpenRouter benchmark (`46` assets, `25` queries). Commercial reference equivalents use `config.toml`'s `[costs]` baseline (`$0.15 / 1M` prompt tokens, `$0.60 / 1M` completion tokens).

### 7.1 Measured Cost & Latency Breakdown (`data/sia_v3.db`)

| Flow & Step | Invocations | Prompt Tokens | Completion Tokens | Avg Latency | Actual `:free` Cost | Equivalent Commercial Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ingestion` — `DeckSubagent:step_1`** | `21` | `50,903` | `79,119` | `13.62 s` | `$0.00` | `$0.055107` (`$0.002624` / deck) |
| **`ingestion` — `DocumentSubagent:step_1`** | `22` | `48,964` | `76,087` | `14.08 s` | `$0.00` | `$0.052997` (`$0.002409` / pdf) |
| **`ingestion` — `CodeRepoSubagent` (steps 1–3)** | `7` LLM + `19` local reads | `34,088` | `13,168` | `9.32 s` / step (`21.76 s` / repo) | `$0.00` | `$0.013014` (`$0.004338` / repo) |
| **`ingestion` — `RepoBoundaryAgent:step_1`** | `1` (batch-wide) | `602` | `758` | `8.69 s` | `$0.00` | `$0.000545` |
| **`ingestion` — `embed_and_commit`** | `46` | `13,398` | `0` | `0.98 s` | `$0.00` | `$0.002010` (`$0.000044` / asset) |
| **`ingestion` — `deterministic_extract`** | `46` | `0` | `0` | `16.43 ms` | `$0.00` | `$0.00` |
| **Ingestion Total (46 assets)** | **`163` trace steps** | **`147,955`** | **`169,132`** | **`724.39 s`** *(seq)* | **`$0.00`** | **`$0.123672` (`$0.002689` / asset)** |
| **`discovery` — `QueryDecomposer:step_1`** | `25` | `22,893` | `43,281` | `7.02 s` | `$0.00` | `$0.029403` (`99.85%` of query cost) |
| **`discovery` — `embed_query`** | `25` | `301` | `0` | `0.85 s` | `$0.00` | `$0.000045` |
| **`discovery` — `rerank`** | `25` | `0` | `0` | `0.86 s` | `$0.00` | `$0.00` *(OpenRouter `:free` rerank)* |
| **`discovery` — `acl_prefilter`** | `25` | `0` | `0` | `2.32 ms` | `$0.00` | `$0.00` |
| **Discovery Total (25 queries)** | **`101` trace steps** | **`23,194`** | **`43,281`** | **`8.73 s` / query** | **`$0.00`** | **`$0.029448` (`$0.001178` / query)** |

### 7.2 Scaling Architecture & Cost Projections

| Corpus Scale | Initial Ingest Equivalents | Incremental Re-Crawl (10% Changed) | Float32 Vector Footprint (`4096`-dim) | Operational Strategy |
| :---: | :---: | :---: | :---: | :--- |
| **`46` assets** *(Prototype)* | `~ $0.12` | `~ $0.01` (`90%` hash-skipped) | `~ 0.75 MB` | Single SQLite WAL DB + exact NumPy cosine kNN (`< 2 ms`) |
| **`1,000` assets** | `~ $2.69` | `~ $0.27` | `~ 16.4 MB` | Add async worker pool (`4–8` concurrent extractors) within paid RPM limits |
| **`10,000` assets** | `~ $26.89` | `~ $2.69` | `~ 163.8 MB` | Batch incremental crawls (`content_hash`), exact NumPy remains sub-`20 ms` in RAM |
| **`100,000+` assets** | `~ $268.90` | `~ $26.89` | `~ 1.64 GB` | Swap `VectorIndex` → `sqlite-vec` / `pgvector` + FastAPI over existing `DiscoveryService` |

- **Immediate Latency & Cost Optimization Lever:** Notice that `QueryDecomposer:step_1` generated `43,281` completion tokens (`~1,731` completion tokens/query, `7.02 s` avg) solely because a reasoning model (`:free`) emitted long internal reasoning chains before returning a ~120-token JSON object. Switching `QueryDecomposer` via config to a fast non-reasoning JSON model cuts query latency from `~8.7 s` down toward **`~1.5 s`** and cuts discovery token cost by **`> 5x`** without touching core code.
- **Crawler Resilience Under Rate Limits:** `OpenAICompatibleChatAdapter` enforces bounded exponential backoff with jitter on `408/429/5xx`, fails over sequentially across configured `chat_fallback_models` / `vision_fallback_models`, tracks every fallback in `traces`, caps input text (`14,000` / `12,000` chars) and tool iterations (`code_agent_max_steps = 3`), and short-circuits unchanged `APPROVED` assets at `0` tokens via SHA-256 `content_hash`.

---

## 8. Assumptions, Constraints, and Known Limitations

1. **Folder Crawl Boundary Assumption:** Single-asset/URL intake identifies asset units directly. Unknown batch folder crawls assume non-overlapping asset boundaries where code repositories occupy discrete subtrees (not interleaved with unrelated standalone pitch decks inside the same directory); Tier 3's tree skeleton (`max_depth = 4`, `max_entries = 200`) assumes repo roots sit within four directory levels of an unresolved code subtree.
2. **Conditional Disclaimers vs. Obsolescence (`SIA-A043`):** Without dataset-specific wording, reasoning models can misinterpret forward-looking notes (*"Superseded sections may be updated in the 2025 edition"*) as whole-asset deprecation. Tightening Rule 4 in `_SHARED_GUIDELINES` to explicitly exempt future/section-level remarks is a clean next generalization improvement.
3. **Regional Drive Placement vs. Global Authorship:** Global CoE assets stored inside regional shared folders (e.g., `drives/AMER/Global CoE/...`) occasionally inherit the parent folder's region (`AMER`) instead of `Global` (`SIA-A040`, `SIA-A042`, `SIA-A044` in `sia_v3.db`) when document copy lacks an explicit global declaration.
4. **Crawl Ordering on Unanchored Variants:** When sibling regional editions lack an explicit `ER#` or `Final/` master file, batch traversal order determines which asset is initially ingested as a standalone peer before subsequent variants resolve.
5. **Missing `ER#` Identifiers in Source Repositories:** Code repositories that do not contain an `ER-XXXX` string in `README.md` or source code (e.g., `fs-mobile-app`, `SIA-A021`) leave `er_number = None` unless provided via `--er` / review form at intake—though `IMPLEMENTS` lineage links still attach via shared customer/domain matching.
6. **Sequential Batch Throughput & External Sandbox:** On OpenRouter `:free` tiers, ingesting `46` assets sequentially took `724.39 s` (`~15.7 s` average including rate-limit pauses and reasoning latency). Moving `ingest_folder` onto an `asyncio` bounded worker semaphore requires commercial RPM/TPM quotas.
7. **Prototype Scope Cuts:** All starter assets are English (`pdf_render_max_pages = 5` caps scanned PDF vision costs); enterprise SSO, real SharePoint/GitHub webhook listeners, and multi-tenant Postgres row-level security are intentionally deferred to the production integration phase behind the existing `AssetStore` and `UserContext` boundaries.
