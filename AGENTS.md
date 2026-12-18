# AGENTS.md — Sales Intelligence Agents (SIA) Engineering & Architecture Guide

This document is the single source of truth for any AI coding agent or engineer continuing work in this repository without prior chat history. Follow every rule below strictly.

> **Living Document Rule:** Keep `AGENTS.md` up to date whenever work changes the codebase or constraints. If you add/rename modules, change schemas, adjust OpenRouter model slots/env vars, discover environment/API quirks, introduce new coding conventions, or complete milestones, update `AGENTS.md` before finishing your task so the next agent never relies on stale instructions.

---

## 1. Project Context & Scope

We are building **Sales Intelligence Agents (SIA)** for the technical challenge defined in [Technical Challenge Sales Intelligence Agents.docx](Technical%20Challenge%20Sales%20Intelligence%20Agents.docx) using the synthetic corpus in [SIA_Starter_Pack/README.md](SIA_Starter_Pack/README.md).

The system consists of two AI copilots sharing one persistent asset store:
1. **Ingestion Copilot (Write Path):** Intakes raw assets (`pptx` decks, `pdf` documents including scanned PDFs, and code repositories), extracts compact structured representations deterministically, drafts 3-block metadata with per-field confidence + evidence + candidate lineage edges via OpenRouter free models, presents a human-in-the-loop review/edit/approve workflow, and incrementally commits approved assets, relationships, and embeddings.
2. **Discovery Copilot (Read Path):** Accepts natural-language queries on behalf of an authenticated user, decomposes semantic intent vs. metadata filters, enforces **zero-leak RBAC permissions**, executes hybrid retrieval (dense vector + lexical FTS5 + metadata/ER# lookup + lineage expansion), reranks for relevance, version freshness, deduplication, and asset-type variety, renders match explanations + lineage, and detects/logs `no_match` content gaps.

### Critical Evaluation & Starter Pack Rules
- **Who MAY vs. MUST NOT read `SIA_Starter_Pack/gold/`:**
  - **Runtime system prohibition (strict):** The actual SIA application—specifically `src/sia/extractors/`, `src/sia/ingestion/`, `src/sia/discovery/`, `src/sia/store/`, `src/sia/llm/`, and `src/sia/ui/`—MUST NEVER read, import, lookup, or hardcode per-asset answers from `SIA_Starter_Pack/gold/` (`manifest.csv`, `metadata/`, `relationships.csv`, `queries.json`). Never build lookup tables keyed by starter-pack filenames, `asset_id`s, or `er_number`s from `gold/`; all runtime logic must generalize to unseen held-out assets during the live review.
  - **Developer / coding-agent reference allowed:** AI coding agents and human engineers building this repo **MAY inspect `SIA_Starter_Pack/gold/`** as a reference specification to understand expected schema structure, controlled taxonomy patterns (e.g. hierarchical `industry`, `asset_purpose` conventions, `Confidential` customer masking), relationship semantics, and edge cases—and `src/sia/eval/` reads `gold/` for offline benchmarking (`sia eval`).
- `SIA_Starter_Pack/reference/users.csv` and `SIA_Starter_Pack/reference/access_rules.txt` are configuration fixtures for user identities and RBAC rules.
- **Baseline / Current POC Framing:** Treat the baseline workflow described in the Problem Statement (manual metadata entry by content managers, filename/folder search across four regional drives, and disconnected code repositories without explicit lineage) as the baseline POC from which the enterprise design evolves.
- **Incremental Ingestion (Held-Out Live Review Requirement):** Never wipe and rebuild the catalog on ingest. Upsert by canonical `source_location` / `asset_id` and skip unchanged assets using `content_hash` so new assets can be added seamlessly during live evaluation.

---

## 2. Architectural Rules (Strict Layer Isolation)

### Rule 1: Frontend (Streamlit) and Core Logic MUST Be 100% Independent
- **Zero UI imports in core:** Modules under `src/sia/` outside `src/sia/ui/` MUST NEVER import `streamlit`, `fastapi`, `starlette`, or any web/UI framework.
- **UI is a thin adapter:** `src/sia/ui/` (Streamlit) may ONLY call public service APIs/functions in `src/sia/services/` (or `copilots/`) passing and receiving typed Pydantic DTOs from `src/sia/schemas.py`.
- **Swappability guarantee:** Replacing Streamlit with FastAPI later must require **zero edits** to core modules—only adding a new `src/sia/api/` layer wrapping the exact same service functions.
- **No authoritative state in `st.session_state`:** Drafts, review edits, approved assets, lineage edges, observability traces, and content gaps MUST be persisted in SQLite (`src/sia/store/`). `st.session_state` is only for transient widget state (selected filters, current view ID).
- **CLI parity:** `src/sia/cli.py` (`sia` command) MUST invoke the exact same core service functions as Streamlit.

### Rule 2: Separate Write Path and Read Path
- Unapproved drafts (`review_status = "DRAFT"` or `"PENDING_REVIEW"`) MUST NEVER be returned by Discovery retrieval. Only `"APPROVED"` assets are searchable (interactive UI defaults to human approval; CLI batch ingestion may expose an explicit `--auto-approve` flag solely for automated evaluation/benchmarking).

### Rule 3: Target Repository Structure
Maintain clean module boundaries under `src/sia/`:

```text
src/sia/
  __init__.py
  config.py              # Pydantic Settings loading config.toml -> .env -> env vars -> CLI overrides
  schemas.py             # Canonical Pydantic v2 DTOs (3-block metadata, drafts, queries, cards, traces)
  llm/
    ports.py             # ChatPort, EmbedPort, RerankPort protocols + provider-neutral Attachment DTO
    runner.py            # Lightweight bounded AgentRunner (Pydantic output validation, repair retry, tool loop)
    openrouter.py        # OpenRouter / OpenAI-compatible HTTP adapters implementing the 3 ports
    factory.py           # Config-driven provider/slot factory enforcing paid_model=false guardrail & DryRun mock
  extractors/
    base.py              # ExtractionResult contract + content_hash + safe file helpers
    pptx_extractor.py    # Minimal deterministic PPTX reader (slides, tables, charts, speaker notes, slide_count)
    pdf_extractor.py     # PDF text reader + low-text scan detection (raw PDF or rendered image fallback, page_count)
    repo_tools.py        # Safe read-only repo primitives (tree skeleton, file_count, LOC, read_file, search_in_repo)
    dispatcher.py        # Dispatches asset unit (deck | pdf | repo) -> deterministic seed/payload
  store/
    db.py                # SQLite connection, migrations/DDL, CRUD for assets, drafts, edits, gaps, traces
    fts.py               # SQLite FTS5 lexical index + BM25 scoring
    vector_index.py      # Dense embeddings persisted in SQLite BLOB + NumPy cosine similarity
    lineage_store.py     # Typed directed edges + ER# co-engagement graph queries
  ingestion/
    crawler.py           # Incremental walker (content_hash skip) + 3-tier repo-root boundary detection
    orchestrator.py      # Ingestion Orchestrator: tree disambiguation, subagent routing, cross-asset lineage
    workers.py           # 3 specialized subagents: DeckSubagent, DocumentSubagent, CodeRepoSubagent (bounded tools)
    taxonomy.py          # Canonical/controlled vocabularies + post-LLM normalization helpers
    lineage.py           # Cross-asset relationship proposer (ER#, entity/URL overlap, semantic similarity)
    service.py           # Public IngestionService: intake -> orchestrate -> draft -> review/edit diff -> commit
  discovery/
    acl.py               # RBAC policy engine implementing access_rules.txt
    decomposer.py        # NL query -> QueryDecomposition (soft vs hard filters, ER#/region synonyms)
    retriever.py         # Pre-ACL-filtered hybrid retrieval (vector + FTS5 + metadata/ER# + RRF + 1-hop lineage)
    reranker.py          # RerankPort + superseded suppression + region-aware variant dedup + variety mixer
    service.py           # Public DiscoveryService: query -> decompose -> retrieve -> rerank -> cards + gaps
  observability/
    tracer.py            # Step-level tracing context manager (tool/model, latency_ms, tokens, est_cost, edit diffs)
  eval/
    evaluator.py         # Offline evaluator against SIA_Starter_Pack/gold/ (never imported at runtime)
  cli.py                 # CLI entrypoint: sia ingest | sia query | sia eval | sia ui
  ui/
    app.py               # Streamlit entrypoint (pure presentation layer)
    context.py           # Cached UIRuntime factory wiring Settings, AssetStore, and services
    views.py             # Thin tab views: Discovery, Ingestion & Review, Catalog, Observability & Gaps
tests/                   # Pytest unit/integration tests (mock OpenRouter; deterministic offline runs)
docs/                    # Problem Framing Note, Architecture diagrams (Mermaid), Solution Design report
```

---

## 3. LLM Abstraction, Config & Free-Tier Guardrails

1. **Three-Port Architecture (`src/sia/llm/ports.py`):**
   - Core agents, ingestion, and discovery depend ONLY on three provider-agnostic protocols: `ChatPort`, `EmbedPort`, and `RerankPort` (with provider-neutral `Attachment` DTOs for PDFs/images).
   - Switching from OpenRouter `:free` models to OpenRouter paid models or direct OpenAI API (`OPENAI_API_KEY`) must require only `.env`/config changes or swapping an adapter in `llm/factory.py`—zero edits to agents, store, or UI.
2. **Provider & Paid-Model Safety Flag (`config.toml` + `config.py`):**
   - Non-secret defaults (provider, models, fallbacks, token/timeout limits, extraction caps, retrieval thresholds, paths) live in `config.toml` at the repo root (or `SIA_CONFIG_FILE` / `--config`), so changing models or thresholds never requires editing Python source code. Secret API keys belong in `.env` (see `.env.example`).
   - Default provider uses **OpenRouter API** (`https://openrouter.ai/api/v1`) via `OPENROUTER_API_KEY` from `.env` (never commit secrets).
   - **`paid_model: bool = False` (in `config.toml` / `SIA_PAID_MODEL=false`):** By default, `llm/factory.py` MUST reject any configured model ID that is not `:free` (or non-free provider) unless `paid_model=True` is explicitly set in config.
3. **Configurable Model Slots (via `config.py` / env vars):**
   - `SIA_CHAT_MODEL` / `SIA_VISION_MODEL`: default `nvidia/nemotron-3.5-super-vl:free` in `config.toml`, with ordered fallback list (`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`, `openrouter/free`). Vision supports raw PDF or rendered page images via `Attachment` for scanned PDFs (`scan_0042.pdf`).
   - `SIA_EMBED_MODEL`: Embedding model via `EmbedPort` (`POST https://openrouter.ai/api/v1/embeddings`, default `nvidia/nemotron-3.5-embed-8b:free`). Store `(embed_model, dimensions)` alongside vectors in SQLite so switching embedding models cleanly prompts `sia reindex-embeddings` instead of mixing incompatible vector spaces.
   - `SIA_RERANK_MODEL`: Reranking model via `RerankPort` (`POST https://openrouter.ai/api/v1/rerank`, default `nvidia/nemotron-3.5-rerank-8b:free`), with deterministic local fallback if unavailable or rate-limited.
4. **Resilience & Cost Hygiene:**
   - Exponential backoff with jitter on `429` / `5xx` and automatic model fallback within configured `:free` alternatives; record every fallback in `AgentTraceStep`.
   - **Compact input before LLM calls:** Never dump raw binary decks or entire repo trees into prompts blindly. Extract compact structured text for PPTX/repos/text-PDFs; for scanned PDFs (`scan_0042.pdf`), multimodal PDF or page-image input may be passed cleanly via `Attachment`.
   - **Content-hash caching:** Skip re-extracting/re-embedding unchanged assets on incremental runs unless `--force` is passed.
   - **Observability cost tracking:** Log actual tokens (`prompt_tokens`, `completion_tokens`), latency (`latency_ms`), actual cost (`0.0` for `:free`), AND `estimated_equivalent_cost_usd` (reference production rate) for the Scale & Cost analysis.
   - **Mockable gateway:** Tests and offline dry-runs swap in deterministic fakes implementing `ChatPort` / `EmbedPort` / `RerankPort` with zero network calls.

---

## 4. Data Model & Domain Invariants

### Three-Block Metadata Schema
Preserve compatibility with the starter pack schema (`gold/metadata/*.json` format) while keeping review lifecycle explicit:
- **`common`**: `asset_id`, `er_number`, `title`, `asset_type` (`"deck" | "pdf" | "repo"`), `file_name`, `location` (`source_location`), `local_path`, `owner`, `region` (`AMER | EMEA | APAC | India | Global`), `language`, `created_date`, `updated_date`, `access_level` (`"public" | "internal" | "client_confidential"`), `allowed_groups` (`list[str]`), `status` (`"current" | "superseded"`), `superseded_by`, `variant_of`, `duplicate_of`, `translation_of`, `supersedes`.
  - Add operational tracking fields separately or in store metadata: `review_status` (`"PENDING_REVIEW" | "APPROVED" | "REJECTED"`), `content_hash`, `approved_by`, `approved_at`.
- **`business_context`**: `industry` (`list[str]`, hierarchical e.g. `"Manufacturing > Automotive > Connected Vehicles"`), `solution_area` (`list[str]`), `persona` (`list[str]`), `asset_purpose` (`str`, e.g. `"Pitch"`, `"Case study"`, `"Accelerator"`, `"Reference architecture"`, `"Point of view"`, `"Solution brief"`, `"Capability overview"`, `"Proposal"`), `customer` (`str`, `"Confidential"` when masked), `business_problem` (`str`), `outcomes` (`list[str]`), `technology` (`list[str]`).
- **`asset_specific`**:
  - `deck`: `slide_count`, `has_speaker_notes`, `version`, `language`
  - `pdf`: `page_count`, `scanned`, `language`
  - `repo`: `languages`, `frameworks`, `apis_called`, `databases`, `has_readme`, `deployable`, `file_count`, `lines_of_code`
- **Drafting metadata:** Every LLM-drafted field carries `confidence` (`0.0–1.0`) and an `evidence` snippet/citation from extracted content. Human edits during review are stored as structured `HumanReviewEdit` diffs (`field_path`, `old_value`, `new_value`, `editor`, `timestamp`).

### Access Control & Discovery Architecture Invariants
- **Pre-Retrieval RBAC (`access_rules.txt`):** Compute permitted `APPROVED` asset IDs BEFORE vector, FTS5, metadata, or lineage retrieval—and re-filter `related_assets` during card hydration so an `internal` asset never leaks a restricted neighbor's title (`0` permission leaks target):
  - `public` → visible to all users.
  - `internal` → visible to any user in group `all-employees`.
  - `client_confidential` → visible ONLY if `set(user.groups) & set(asset.allowed_groups)` is non-empty OR `"content-admins"` in `user.groups`.
- **Soft vs. Hard Query Decomposition:** Treat `industry` (hierarchical prefix match), `region` (with synonym mapping e.g. `"European"` → `"EMEA"`, `"Global"` compatible), `persona`, `solution_area`, and `technology` as weighted soft boosts; apply hard filters only for explicit `er_number` or explicit type/purpose constraints (`"Case studies only"`, `"code accelerators"`).
- **Lineage, Dedup & Variety:** Support typed directed edges (`VARIANT_OF`, `DUPLICATE_OF`, `SUPERSEDES`, `REFERENCES`, `CASE_STUDY_OF`, `PRECEDES`, `IMPLEMENTS`) plus shared `er_number` grouping. Expand accessible 1-hop neighbors into the ~25-candidate pool before reranking. Unless `er_number` or archival inclusion is explicitly requested, suppress `status == "superseded"`, collapse `VARIANT_OF`/`DUPLICATE_OF` clusters (preferring the variant matching `user.region`), and apply diminishing-returns variety mixing in Top-5.
- **No-Match Handling:** When top post-ACL scores and domain alignment fall below calibrated threshold, report `no_match = True` plainly, label any closest items as `partial_match`, and record `{query, user_id, decomposed_filters, top_score}` in `content_gaps`.

### Ingestion Architecture: Orchestrator + 3 Specialized Subagents & Minimal Deterministic Code
Keep brittle path/filename heuristics minimal—deterministic code handles safe I/O, hashing, exact counts, schema validation, and tool sandboxing, while specialized LLM subagents interpret messy paths, speaker notes, scanned PDFs, and code repositories:
- **Intake Contract & 3-Tier Repo-Root Detection (Never hardcode `repos/`):**
  - *Single-asset intake (Flows A/B):* Source type or GitHub URL identifies the asset unit directly (`0` boundary LLM calls).
  - *Unknown folder crawl (`sia ingest <folder>`):* Assumes non-overlapping asset boundaries and handles arbitrary layouts in 3 tiers:
    1. **Tier 1 (Deterministic fast-path, `0` LLM calls):** Directories containing `.git/` are authoritative repo roots (stop descending); subtrees containing only `.pptx`/`.pdf` files are crawled file-by-file.
    2. **Tier 2 (Code subtree trigger):** Outside `.git/`, if a directory subtree contains source files or project manifests (`.py`, `.dart`, `.js`, `.jsx`, `.ts`, `package.json`, `pyproject.toml`, `requirements.txt`, `pubspec.yaml`, `Dockerfile`, `docker-compose.yml`), flag the highest code-bearing subtree as an unresolved code subtree without splitting sub-packages (`ingestion/` + `dashboard/` inside `telematics-pdm-accelerator` must remain 1 repo).
    3. **Tier 3 (Orchestrator boundary resolution):** Pass a compact directory-tree skeleton (depth 3–4, filenames only, no contents) to the Orchestrator LLM once to return exact `repo_roots`. Any documents outside `repo_roots` remain standalone assets; docs inside a `repo_root` belong to that repo.
- **3 Asset-Type Subagents (Bounded Calls for `:free` Rate Limits):**
  - **`DeckSubagent`:** Receives compact slide text + speaker notes (`notesSlide`) + raw path string → **1 structured LLM call** (optional `read_slides` tool only when huge decks exceed budget).
  - **`DocumentSubagent`:** Receives compact extracted text for text-rich PDFs (**1 call**); if low text/scanned (`scan_0042.pdf`), sends raw PDF or rendered page images to `SIA_VISION_MODEL` (**1 call**).
  - **`CodeRepoSubagent`:** Receives deterministic seed dossier (directory tree, `README.md` if present, manifests, exact `file_count`/`lines_of_code`/`languages`) + read-only tools (`read_file`, `search_in_repo`) capped at **`max_steps=3`**. Handles README-less repos (`fs-mobile-app`) and multi-service monorepos (`telematics-pdm-accelerator`) in 1–3 calls.
- **Deterministic Overrides & Cross-Asset Lineage:** Deterministic metrics (`slide_count`, `page_count`, `file_count`, `lines_of_code`, `has_readme`, `scanned`) overwrite LLM guesses. The **Orchestrator** then runs cross-asset lineage proposal against existing assets in the SQLite store (`er_number`, entity/URL matches, semantic similarity) before saving `PENDING_REVIEW`.

---

## 5. Coding Standards & Environment Rules

- **Python & Package Manager:** Python **3.15+** managed via `uv` (`uv add <pkg>`, `uv run ...`). Never hand-edit `.venv`.
- **Python 3.15 Compatibility:** Prefer pure-Python or standard binary-wheel-safe dependencies (`pydantic`, `pydantic-settings`, `httpx`, `python-pptx`, `pypdf`, `numpy`, `streamlit`, `pytest`, `ruff`). Avoid heavy C++/Rust vector DB servers (`chromadb`, `faiss-cpu`, etc.) unless verified to install cleanly on Python 3.15.2; SQLite + FTS5 + NumPy embeddings is fast, zero-daemon, and portable.
- **System Binaries Available:** `pdftotext`, `pdftoppm`, `libreoffice`, `sqlite3`, `docker` are available; `tesseract` and `node`/`npm` are NOT installed in `PATH`.
- **Code Quality:**
  - Strict type annotations on all functions, Pydantic models for all boundaries.
  - Small, single-purpose functions with shallow nesting and early returns; no duplicate logic.
  - Docstrings on public classes/functions + concise "why" comments explaining architectural trade-offs (scored directly in the rubric).
  - Never suppress exceptions silently; raise domain errors or log structured failure traces.
- **Verification Gate Before Finishing Any Task:**
  - Run `uv run pytest` (all unit/integration tests pass using mocked OpenRouter client).
  - Run `uv run ruff check src tests` (when `ruff` is installed) or fix lint/type issues cleanly.
  - Verify core modules have zero `streamlit`/`fastapi` imports (enforce via a unit test!).

---

## 6. Milestone Tracker (Keep Updated As Work Progresses)

*Update checkboxes and notes here whenever a milestone is completed or the plan evolves.*

- [x] Inspect challenge brief, `SIA_Starter_Pack`, and system environment
- [x] Create `AGENTS.md` architectural & coding contract
- [x] Write 1-page Problem Framing Note (`docs/problem_framing_note.md`)
- [x] Create Architecture Diagram (`docs/architecture.md`) — *Ingestion & Discovery complete*
- [x] Add core dependencies (`pyproject.toml`) & implement `config.py`, `schemas.py`, `observability/tracer.py`
- [x] Implement `llm/` (`ports.py`, `runner.py`, `openrouter.py`, `factory.py` with `paid_model=false` guardrail)
- [x] Implement `extractors/` (minimal PPTX/PDF readers, scan detection, read-only repo tools)
- [x] Implement `store/` (SQLite schema, FTS5, NumPy vector store, lineage graph, incremental hashing)
- [x] Implement `ingestion/` (incremental crawler + 3-tier repo-root detection, Orchestrator + 3 subagents, lineage proposer, review/commit service)
- [x] Implement `discovery/` (query decomposer, pre-retrieval RBAC, hybrid RRF, dedup/diversity reranker, no-match gap logger)
- [x] Implement `cli.py` (`sia ingest`, `sia query`, `sia eval`, `sia ui`)
- [x] Implement `ui/` (thin Streamlit app for Flows A–D + Observability + Content Gaps)
- [x] Implement `eval/evaluator.py` & benchmark harness against `SIA_Starter_Pack/gold/` *(live OpenRouter `:free` evaluations & error analysis completed: `eval_report.json` → `eval_report_v2.json` → `eval_report_v3.json`)*
- [x] Write `README.md` with setup, config, ingestion, query, UI, and eval instructions
- [x] Write Solution Design & Implementation report (`docs/solution_design_and_implementation.md`)
