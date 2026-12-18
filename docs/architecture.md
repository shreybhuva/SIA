# System Architecture — Sales Intelligence Agents (SIA)

> **Status:** Complete end-to-end architecture for both **Ingestion Copilot (Write Path)** and **Discovery Copilot (Read Path)**.

---

## 1. Design Principles

1. **Write Path / Read Path Separation:** Ingestion drafts (`PENDING_REVIEW`) never enter Discovery search until explicitly `APPROVED` by a human reviewer (or `--auto-approve` in offline evaluation).
2. **Core vs. UI Isolation:** All orchestration, extraction, storage, and LLM calls live in pure Python under `src/sia/`. Streamlit (`src/sia/ui/`) and CLI (`src/sia/cli.py`) are thin adapters over shared service APIs—allowing a future FastAPI layer with zero core changes.
3. **Minimal Deterministic Code + Bounded Tool-Use:** Deterministic code handles only reliable systems tasks (hashing, safe file reading, exact counts, schema validation, RBAC, and transactional storage). Semantic reasoning over messy folder paths, speaker notes, scanned PDFs, and code repositories is delegated to specialized subagents with bounded call budgets.

---

## 2. Ingestion Copilot (Write Path) Architecture

### Architecture Flow

```mermaid
flowchart TD
    IN["Intake: Single Asset / URL or Unknown Folder Crawl"] --> HASH["Incremental Gate: Compute content_hash & Check Store"]
    HASH -->|"Unchanged & APPROVED"| SKIP["Skip (0 LLM Calls)"]
    HASH -->|"New or Modified"| TIER1{"Tier 1: Explicit Repo / .git / Docs-Only?"}

    TIER1 -->|"Docs-only (.pptx / .pdf)"| ORCH["Ingestion Orchestrator Agent"]
    TIER1 -->|"Explicit Repo or .git Root"| ORCH
    TIER1 -->|"Tier 2: Unresolved Code Subtree"| TREE["Compact Directory Tree (depth 3-4, no contents)"]
    TREE -->|"Tier 3: 1 LLM Boundary Call"| ORCH

    ORCH -->|"deck (.pptx)"| DECK["DeckSubagent (Slides + Speaker Notes + Path Context)"]
    ORCH -->|"pdf (.pdf)"| DOC{"DocumentSubagent: Extractable Text?"}
    DOC -->|"Text-rich PDF"| DOCTXT["1 Compact Text LLM Call"]
    DOC -->|"Scanned / Low-text PDF"| DOCMM["Multimodal Vision Call (Raw PDF or Rendered Pages)"]
    ORCH -->|"repo (dir)"| REPO["CodeRepoSubagent (Seed Dossier + Bounded Tools: read_file, search_in_repo <= 3 steps)"]

    DECK --> MERGE["Deterministic Stat Merge + Taxonomy Normalization"]
    DOCTXT --> MERGE
    DOCMM --> MERGE
    REPO --> MERGE

    MERGE --> LINEAGE["Cross-Asset Lineage Proposer (Query Store: ER#, Entities, Similarity)"]
    LINEAGE --> DRAFT[("SQLite Store: PENDING_REVIEW Draft + Candidate Edges")]
    DRAFT --> REVIEW["Human Review Form (Low-Confidence & ACL Highlights + Edit Diffs)"]
    REVIEW -->|"Approve"| COMMIT["Atomic Commit: APPROVED + Embeddings + FTS5 + Lineage Graph"]

    ORCH -.-> TRACE[("Observability Store: Latency, Tokens, Retries, Edit Diffs")]
    MERGE -.-> TRACE
    COMMIT -.-> TRACE
```

---

### Key Design Decisions

#### A. Reliable Repo-Root Detection for Unknown Data (`3-Tier Resolution`)
Relying on hardcoded directory names (e.g., `corpus/repos/`) fails on unseen held-out folders, while splitting on any `requirements.txt` or `package.json` would wrongly break multi-service monorepos (for example, `telematics-pdm-accelerator` contains `docker-compose.yml` + `README.md` at the root alongside `ingestion/requirements.txt` and `dashboard/package.json` with no `.git`).

- **Explicit Intake Assumption:**
  - *Single-asset / GitHub intake (Flows A & B):* The asset type or repo root URL is provided directly (`0` discovery LLM calls).
  - *Batch folder crawl (`sia ingest <folder>`):* Assumes non-overlapping asset boundaries resolved by three tiers:
    1. **Tier 1 (Deterministic fast-path, `0` LLM calls):** Directories with `.git/` are authoritative repo roots (crawler stops descending); subtrees containing only `.pptx`/`.pdf` files are queued file-by-file.
    2. **Tier 2 (Code subtree trigger):** When encountering source files or project manifests (`.py`, `.dart`, `.js`, `.jsx`, `.ts`, `package.json`, `pyproject.toml`, `requirements.txt`, `pubspec.yaml`, `Dockerfile`, `docker-compose.yml`) outside `.git/`, flag the highest code-bearing subtree as an unresolved code subtree instead of descending per-file.
    3. **Tier 3 (Orchestrator boundary classification):** Send one compact directory-tree skeleton (folder/file names up to depth 3–4, ~200–400 tokens, no file contents) to the Orchestrator LLM to return exact `repo_roots`. Documents outside `repo_roots` are ingested standalone; files inside a `repo_root` belong to that repo asset.

#### B. Orchestrator + 3 Specialized Asset Subagents
1. **`DeckSubagent` (`deck`):** Receives compact slide text, **speaker notes** (`notesSlide`, which carry `ER-XXXX`, target personas, and lifecycle/pilot cues), and raw path context. Runs in **1 structured LLM call** (with an optional `read_slides` tool only if a large deck exceeds token budget).
2. **`DocumentSubagent` (`pdf`):** Extracts text per page deterministically. Text-rich PDFs use **1 compact text LLM call**; scanned/low-text PDFs (e.g., `scan_0042.pdf`) route seamlessly to `SIA_VISION_MODEL` using raw PDF input (when supported by the OpenRouter model) or rendered page images as fallback.
3. **`CodeRepoSubagent` (`repo`):** Receives a deterministic seed dossier (tree + `README.md` if present + manifests + exact `file_count`/`lines_of_code`/`languages`) plus read-only tools (`read_file`, `search_in_repo`) capped at **`max_steps = 3`**. If `README.md` is thorough, it finishes in **1 call**; if `README.md` is missing (e.g., `fs-mobile-app`), it inspects key source files (`lib/main.dart`, `lib/services/api_client.dart`) to infer customer, APIs, and purpose in 2–3 calls.

#### C. Deterministic Guardrails & Cross-Asset Lineage
- **Exact Technical Counts:** Deterministic extractors overwrite `slide_count`, `page_count`, `file_count`, `lines_of_code`, `has_readme`, and `scanned` so numeric fields are never hallucinated.
- **Per-Field Confidence & Evidence:** Every drafted field carries `{value, confidence (0.0–1.0), evidence}` so the Review Form flags uncertain fields (`< 0.75`) and `client_confidential` permissions for reviewer sign-off.
- **Cross-Asset Lineage Proposal:** Because subagents examine one asset at a time, the Orchestrator queries the existing Asset Store by `er_number`, extracted entities/domains (e.g., `lumenfiber.example`), and semantic similarity to propose typed relationships (`VARIANT_OF`, `SUPERSEDES`, `CASE_STUDY_OF`, `IMPLEMENTS`, `REFERENCES`, `PRECEDES`).
- **Audit & Incremental Commit:** All reviewer edits are recorded as `HumanReviewEdit` field diffs before atomically updating `APPROVED` status, embeddings, FTS5 index, and bidirectional lifecycle state (`SUPERSEDES` → `status: superseded`).

---

## 3. Discovery Copilot (Read Path) Architecture

### Architecture Flow

```mermaid
flowchart TD
    Q["Natural-Language Query + UserContext (user_id, region, groups)"] --> ACL["Stage 1: Pre-Retrieval RBAC Gate (APPROVED + access_rules.txt)"]
    ACL -->|"Allowed asset IDs"| DEC["Stage 2: Query Decomposer (ChatPort: intent, lexical terms, soft/hard filters)"]
    DEC --> HYB["Stage 3: Pre-Filtered Hybrid Retrieval (~20 candidates via RRF)"]

    HYB --> VEC["Dense Vector Search (EmbedPort + NumPy Cosine)"]
    HYB --> FTS["Lexical Search (SQLite FTS5 BM25)"]
    HYB --> META["Metadata & ER# Affinity Scorer (Hierarchical Industry + Region/Persona)"]

    VEC --> RRF["RRF Fusion + 1-Hop Accessible Lineage Expansion (~25 candidates)"]
    FTS --> RRF
    META --> RRF

    RRF --> RERANK["Stage 4: Semantic Rerank (RerankPort, deterministic fallback if unavailable)"]
    RERANK --> DEDUP{"Explicit ER# or include_archived?"}
    DEDUP -->|"No (Standard Discovery)"| COLLAPSE["Suppress Superseded + Collapse VARIANT_OF Clusters (Prefer User Region) + Variety Mixer (Top 5)"]
    DEDUP -->|"Yes (e.g. ER-2041)"| FULLSET["Preserve Full Engagement Cluster (Ordered current > variant > superseded)"]

    COLLAPSE --> GAP{"Stage 5: Below Match Threshold or Domain Mismatch?"}
    FULLSET --> GAP

    GAP -->|"Strong Match"| CARDS["Hydrate Asset Cards (why_matched + ACL-Filtered related_assets)"]
    GAP -->|"No Strong Match (no_match)"| LOGGAP[("Log to content_gaps + Return Partial Matches Labeled Clearly")]

    ACL -.-> DTRACE[("Observability Store: Latency, Tokens, Model, Fallbacks")]
    DEC -.-> DTRACE
    RERANK -.-> DTRACE
```

---

### Key Design Decisions

#### A. Pre-Retrieval RBAC Enforcement (`0` Leaks by Construction)
- **Write/Read Isolation:** Only assets with `review_status == "APPROVED"` are eligible; drafts under review never appear in Discovery.
- **Pre-Filter Before Retrieval:** `acl.py` computes the permitted `asset_id` set deterministically from `access_rules.txt` (`public`, `internal` requiring `all-employees`, `client_confidential` requiring `user.groups ∩ allowed_groups` or `content-admins`) before vector, FTS5, or metadata scoring executes.
- **Lineage Hydration Guard:** When attaching `related_assets` (`CASE_STUDY_OF`, `IMPLEMENTS`, `REFERENCES`, `VARIANT_OF`, `SUPERSEDES`) to returned cards, every neighbor is re-checked through the same ACL filter so an `internal` asset never leaks a restricted peer's title or existence.

#### B. Soft vs. Hard Filter Decomposition
The Query Decomposer (`ChatPort`, 1 call + deterministic `ER-\d{4}` regex safety check) separates `semantic_intent`, `lexical_terms`, `soft_filters`, and `hard_filters`:
- **Soft Filters (Weighted Boosts, Not Brittle Exclusions):** `industry` (hierarchical prefix matching so `"Manufacturing > Automotive"` matches `"Manufacturing > Automotive > Connected Vehicles"`), `region` (mapping synonyms like `"European"` → `"EMEA"` and treating `"Global"` as broadly compatible), `persona`, `solution_area`, and `technology`. Keeping these soft ensures queries like *"CIO of a European car maker... predictive maintenance"* still surface the matching `CTO`-targeted code repo and `Global` reference architectures.
- **Hard Filters (Only When Explicitly Constrained):** Explicit `er_number` (`"Everything related to ER-2041"`), explicit purpose/type constraint (`"Case studies only"`, `"code accelerators"`), and explicit archival flags.

#### C. Hybrid Retrieval + 1-Hop Lineage Expansion
Inside the permitted pool, **Dense Vector Similarity**, **SQLite FTS5 BM25**, and **Metadata/ER# Affinity** are fused via **Reciprocal Rank Fusion (RRF)**. To prevent cross-modality blind spots (e.g., a code repo whose files lack business persona keywords like `"CIO"`), top anchor hits expand along accessible 1-hop edges (`CASE_STUDY_OF`, `IMPLEMENTS`, `REFERENCES`, and shared `er_number`) to assemble ~25 rich candidates.

#### D. Semantic Rerank, Regional Variant Collapsing & Variety Mixing
1. **`RerankPort`:** Scores the ~25 accessible candidates (`nvidia/nemotron-3.5-rerank-8b:free` via OpenRouter `/api/v1/rerank`, falling back automatically to deterministic RRF + metadata affinity if the endpoint is unavailable/rate-limited).
2. **Lifecycle & Variant Handling:** Unless `er_number` or archival inclusion is explicitly requested, `status == "superseded"` items are penalized/suppressed and `VARIANT_OF` / `DUPLICATE_OF` clusters collapse to **one best representative**—preferring the variant matching `user.region` when available (`AMER` rep sees the `AMER` edition; `EMEA` rep sees `EMEA`), while surfacing sibling editions as collapsed lineage links.
3. **Variety Mixer (Top 5):** Applies a diminishing-returns penalty for repeating the same `(asset_type, asset_purpose)` pair when no single-type constraint is active, promoting complementary bundles (`Pitch` deck + `Case study` PDF + `Reference architecture` / `Accelerator` repo).

#### E. No-Match Detection & Content Gap Logging
If both the calibrated top score and primary domain (`industry` / `solution_area`) alignment fall below threshold, the Discovery Copilot explicitly states that no strong match exists (`no_match = True`), labels up to 3 closest accessible results as `partial_match`, and records `{query, user_id, decomposed_filters, top_score, timestamp}` into SQLite `content_gaps` for content-ops prioritization.

---

## 4. Provider & Layer Modularity Summary

- **3-Port LLM Layer (`llm/ports.py`):** `ChatPort`, `EmbedPort`, and `RerankPort` decouple all agents and retrievers from OpenRouter. `paid_model: bool = False` prevents accidental paid calls; switching to OpenRouter paid models or direct OpenAI keys requires only `.env`/config updates (plus `sia reindex-embeddings` if embedding dimensions change).
- **Presentation Isolation:** `src/sia/ui/` (Streamlit) and `src/sia/cli.py` consume only typed Pydantic DTOs from `IngestionService` and `DiscoveryService`, allowing FastAPI replacement with zero core changes.
