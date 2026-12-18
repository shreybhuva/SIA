# Sample Live Ingestion Dataset (`sample_live_dataset`)

A compact, completely unseen **6-asset test corpus** designed to test **live batch crawling, multi-modal extraction, unseen-domain generalization, lineage resolution, incremental hashing, and RBAC** outside `SIA_Starter_Pack`.

---

## 1. Included Assets & What Each Tests

| # | Path (under `corpus/`) | Type | Unseen Domain / Edge Case Tested | Expected Metadata & Lineage |
| :- | :--- | :- | :--- | :--- |
| 1 | `shared_drives/EMEA_Nordics/Grid_Ops/2025/Final/GridSense_Outage_Copilot_Master_v2.pptx` | `deck` | `ER-3104` only in `[Speaker Notes]`; conditional *"may be updated in the Q3 edition"* note must stay **`current`**; names companion repo | `ER-3104`, `EMEA`, `internal`, `current`, `Pitch`, `Energy & Utilities > ... > Smart Grid`, `NordGrid Energy`, `COO`/`VP Grid Operations` |
| 2 | `shared_drives/APAC_ANZ/regional_adaptations/GridSense_Outage_Copilot APAC.pptx` | `deck` | Space-delimited `APAC` regional edition filename (`_is_regional_edition` regex) | `ER-3104`, `APAC`, `internal`, `current`, `Pitch`, **`VARIANT_OF` → #1** |
| 3 | `accelerators_and_tools/archive_legacy/2022_Legacy_Grid_SCADA_Draft_v1.pptx` | `deck` | Superseded draft in an archive sibling dir near code repo (must NOT be absorbed into repo) | `ER-3104`, `EMEA`, `internal`, **`superseded`**, **`#1 SUPERSEDES #3`** |
| 4 | `shared_drives/EMEA_Nordics/Case_Studies/scan_NordGrid_2025.pdf` | `pdf` | **Image-only scanned PDF** (`0` embedded chars) → triggers `vision_port` + extracts `-38%` restoration / `-24%` SAIDI | `ER-3104`, `EMEA`, `internal`, `current`, `Case study` (`scanned: true`), **`CASE_STUDY_OF` → #1** |
| 5 | `restricted_vault/ApexTel_DEAL/5G_RAN_Energy_Saver_Brief.pdf` | `pdf` | **Unseen domain** (`Telecommunications > Mobile Networks > 5G RAN`) + explicit `CONFIDENTIAL — DEAL TEAM ONLY (deal-team-ER-3219)` | `ER-3219`, `EMEA`, **`client_confidential`** (`allowed_groups: ["deal-team-ER-3219"]`), `Solution brief`, `Confidential` |
| 6 | `accelerators_and_tools/storm_dispatch/outage-dispatch-copilot/` | `repo` | **3-tier boundary check** (NO `.git/`, NO `repos/` folder, nested `ml-forecaster/requirements.txt` + `dispatch-ui/package.json`) + **no root `README.md`** forcing `CodeRepoSubagent` tool exploration (`read_repo_file` / `search_in_repo`) | `ER-3104`, `EMEA`, `internal`, `Accelerator`, Python + TypeScript/React, FastAPI, TimescaleDB, **`IMPLEMENTS` → #1** (`#1 REFERENCES #6`) |

---

## 2. How to Run Live Tests

### Option A: Clean Scratch DB (Recommended First Check)
```bash
# 1. Stage drafts into PENDING_REVIEW or --auto-approve for full end-to-end indexing
uv run sia ingest sample_live_dataset/corpus --auto-approve --db data/live_test.db

# 2. Verify incremental content_hash caching (re-run skips all 6 unchanged assets with 0 LLM calls)
uv run sia ingest sample_live_dataset/corpus --auto-approve --db data/live_test.db
# Expected: Scanned: 6 | Drafted: 0 | Approved: 0 | Skipped: 6 | Failed: 0

# 3. Query the newly ingested Energy & Utilities catalog (EMEA rep U02 -> prefers EMEA Master, hides superseded, returns Case Study + Accelerator)
uv run sia query "Nordic utility storm outage dispatch AI for COO" --user U02 --db data/live_test.db

# 4. Verify zero-leak RBAC on Telecom 5G RAN brief (ER-3219):
#    U01 (AMER AE) must NOT see 5G_RAN_Energy_Saver_Brief.pdf; U06 (content-admins) CAN.
uv run sia query "5G RAN energy optimization PyTorch" --user U01 --db data/live_test.db
uv run sia query "5G RAN energy optimization PyTorch" --user U06 --db data/live_test.db
```

### Option B: Incremental Merge Into Existing v3 Catalog
```bash
cp data/sia_v3.db data/live_merged.db
uv run sia ingest sample_live_dataset/corpus --auto-approve --db data/live_merged.db
SIA_DB_PATH=data/live_merged.db uv run sia ui
```

### Option C: Interactive Review Form Demo (`PENDING_REVIEW` -> Human Approval)
```bash
# Run without --auto-approve, then inspect drafts, confidence badges, and lineage in Streamlit UI
uv run sia ingest sample_live_dataset/corpus --db data/live_review.db
SIA_DB_PATH=data/live_review.db uv run sia ui
```
