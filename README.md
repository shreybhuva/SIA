# Sales Intelligence Agents (SIA)

AI-powered **Ingestion Copilot** (write path) and **Discovery Copilot** (read path) sharing a persistent SQLite + FTS5 + vector asset store.

- [Solution Design & Implementation](docs/solution_design_and_implementation.md)
- [Problem Framing Note](docs/problem_framing_note.md)
- [System Architecture & Diagrams](docs/architecture.md)
- [Engineering & Agent Contract](AGENTS.md)

---

## 1. Prerequisites & Setup

- **Python 3.15+** and [`uv`](https://docs.astral.sh/uv/)
- System tools (`poppler-utils` for `pdftotext` / `pdftoppm` fallback on scanned PDFs; optional if your multimodal model handles raw PDFs directly)
- An OpenRouter API key (or OpenAI key when `paid_model = true` in `config.toml`)

```bash
# 1. Install dependencies into .venv
uv sync

# 2. Configure API key in .env (gitignored)
cp .env.example .env
# Edit .env and set:
#   OPENROUTER_API_KEY="sk-or-..."
```

### Configuration (`config.toml`)

All models, fallbacks, timeouts, token caps, and retrieval thresholds live in [`config.toml`](config.toml) so you never need to edit Python code to change models or parameters:

- **Free-tier guardrail:** `paid_model = false` in `[llm]` blocks any non-`:free` OpenRouter model or paid provider unless explicitly enabled (`paid_model = true` or `--paid-model`).
- **Default `:free` model slots (`[models]`):**
  - `chat_model`: `nvidia/nemotron-3.5-super-vl:free` (fallback: `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`, `openrouter/free`)
  - `vision_model`: `nvidia/nemotron-3.5-super-vl:free` (fallback: `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`, `openrouter/free`)
  - `embed_model`: `nvidia/nemotron-3.5-embed-8b:free`
  - `rerank_model`: `nvidia/nemotron-3.5-rerank-8b:free` (with deterministic local fallback if unavailable)
- **Custom config profiles:** Pass `--config my_config.toml` (or set `SIA_CONFIG_FILE=my_config.toml`).
- **Switching embedding models later:** Run `uv run sia reindex-embeddings` after changing `embed_model`.

---

## 2. How to Run Ingestion

Assets enter as `PENDING_REVIEW` drafts by default (invisible to Discovery search until approved by a human reviewer). For full-corpus batch ingestion or benchmarking, pass `--auto-approve`.

### A. Ingest an Entire Folder (Batch & Incremental)

```bash
# 1. Stage assets into PENDING_REVIEW for human review in Streamlit or CLI:
uv run sia ingest SIA_Starter_Pack/corpus

# 2. Or auto-approve all extracted assets (recommended for full-corpus indexing / eval):
uv run sia ingest SIA_Starter_Pack/corpus --auto-approve
```

**Incremental updates (held-out batches):** Re-running `sia ingest` on the same folder—or on a new held-out batch folder using the same `--db`—automatically skips unchanged `APPROVED` assets via `content_hash` (`0` LLM calls) and ingests only new or modified assets:

```bash
uv run sia ingest /path/to/new_assets_folder --auto-approve
```

### B. Ingest Individual Assets (Flows A & B)

```bash
# Flow A — Ingest a single slide deck (lands in PENDING_REVIEW):
uv run sia ingest \
  "SIA_Starter_Pack/corpus/drives/EMEA/Sales Enablement/Industries/Manufacturing/Automotive/Pursuits/2025/ER-2041 Telematics/Final/Connected Vehicle Telematics - Pitch Deck v3.pptx" \
  --er ER-2041

# Flow B — Ingest a linked code repository referencing the Flow A asset:
uv run sia ingest SIA_Starter_Pack/corpus/repos/telematics-pdm-accelerator \
  --single \
  --source-location "https://github.example.com/accelerators/telematics-pdm-accelerator" \
  --er ER-2041 \
  --related-to SIA-0001
```

### C. Review & Approve Pending Drafts

Review and edit drafts interactively in the Streamlit UI (`uv run sia ui`), or via CLI:

```bash
# List drafts awaiting approval
uv run sia review --list

# Approve a draft (writes APPROVED status, lineage edges, FTS5 index, and embedding)
uv run sia review --approve SIA-0001 --editor U06
```

### D. Offline Dry-Run (No API Calls)

Append `--provider mock` to any `ingest`, `query`, or `ui` command to test the end-to-end pipeline offline without spending OpenRouter rate limits:

```bash
uv run sia ingest SIA_Starter_Pack/corpus --auto-approve --provider mock --db data/mock.db
```

---

## 3. How to Run Discovery Queries

Queries run under a specific user ID from `SIA_Starter_Pack/reference/users.csv` (`U01`–`U07`) so pre-retrieval RBAC (`public`, `internal`, `client_confidential`) is enforced.

### Single Query

```bash
# Flow C — Discovery as EMEA Client Partner (U02)
uv run sia query \
  "I'm meeting the CIO of a European car maker next week about predictive maintenance. What can I show?" \
  --user U02

# Permission check — same query as APAC AE (U03, blocked) vs Deal Team member (U05, allowed)
uv run sia query "KYC onboarding automation with document AI for a bank" --user U03
uv run sia query "KYC onboarding automation with document AI for a bank" --user U05

# Flow D — No good match (logs content gap)
uv run sia query "Public sector tax fraud detection" --user U01
```

### Run a List of Queries (`--queries-file`)

`--queries-file` accepts either a plain text file (one query per line) or a JSON file (`["query 1", ...]` or `[{"query": "...", "user_id": "U02"}, ...]`).

```bash
# Run a plain text list of queries as user U01
uv run sia query --queries-file my_queries.txt --user U01

# Run the starter pack's 25-query benchmark list (uses each entry's user_id)
uv run sia query --queries-file SIA_Starter_Pack/gold/queries.json --json
```

---

## 4. Launch the Streamlit UI

```bash
uv run sia ui
```

The Streamlit UI (`src/sia/ui/`) is a thin presentation adapter over core services and provides four tabs:
1. **Discovery Copilot:** User switcher (`U01`–`U07`), query decomposition view, `Why Matched` reasons, ACL-filtered lineage links, collapsed regional variants, and `no_match` partial labels.
2. **Ingestion & Review:** Single-asset/repo intake, incremental folder crawl, and editable 3-block review form with per-field confidence badges, evidence snippets, restricted-ACL warnings, and logged edit diffs.
3. **Catalog & Lineage:** ACL-filtered catalog browser, committed relationships, and human review edit audit history.
4. **Observability & Gaps:** Per-step latency, token breakdown (input, output, cache read), fallback tracking, actual spend, and logged `content_gaps`.

---

## 5. Evaluation & Tests

```bash
# Ingest corpus + evaluate against SIA_Starter_Pack/gold/ (offline eval suite)
uv run sia eval --ingest-corpus SIA_Starter_Pack/corpus --out eval_report.json

# Or evaluate an already-ingested database
uv run sia eval --db data/sia.db --out eval_report.json

# Run unit & integration test suite (offline deterministic mocks)
uv run pytest -v

# Run linter
uv run ruff check src tests
```

---

## 6. Project Structure

```text
config.toml              # Central non-secret configuration (models, limits, thresholds)
.env.example             # API key template
src/sia/
  config.py              # Pydantic Settings loader (CLI > env > .env > config.toml)
  schemas.py             # Canonical 3-block metadata, draft, query, card, and trace DTOs
  cli.py                 # `sia` CLI entrypoint
  llm/                   # 3-port LLM abstraction (ChatPort, EmbedPort, RerankPort) + AgentRunner
  extractors/            # Minimal PPTX/PDF readers + scan detection + sandboxed repo tools
  store/                 # SQLite store, FTS5 BM25 index, NumPy vector index, lineage graph
  ingestion/             # 3-tier repo-root crawler, Orchestrator, 3 subagents, lineage, IngestionService
  discovery/             # RBAC pre-filter, query decomposer, hybrid RRF retriever, reranker, DiscoveryService
  observability/         # Step-level telemetry (latency, tokens, fallbacks, cost)
  eval/                  # Offline evaluation against SIA_Starter_Pack/gold/
  ui/                    # Thin Streamlit frontend (zero core business logic)
docs/                    # Problem Framing Note, Architecture diagrams & Solution Design report
tests/                   # Automated test suite
```
