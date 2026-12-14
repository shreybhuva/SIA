# Sales Intelligence Agents (SIA): Starter Pack

This pack contains the synthetic corpus and labels for the **Sales Intelligence Agents** technical challenge.
Every company, person and figure in it is fictional.

## What's inside

| Asset type | Count |
| --- | --- |
| Documents (PDF) | 22 |
| Slides (PPTX) | 21 |
| Code repositories | 3 |
| **Total** | **46** |

```
SIA_Starter_Pack/
  corpus/
    drives/            Four regional shared drives (AMER, EMEA, APAC, INDIA), up to 9 folder levels deep.
                       Slides (PPTX) and documents (PDF) live here, as they would in the real drives.
    repos/             Code repositories. In production these come from GitHub (see source_location).
  reference/
    users.csv          Seven mock users with region, role and access groups.
    access_rules.txt   How access levels and groups work.
  gold/
    manifest.csv       Asset ID, type, title, local path and source location for every asset.
    metadata/          Gold-standard metadata, one JSON file per asset.
    relationships.csv  Gold lineage between assets.
    queries.json       25 labelled discovery queries.
```

## Using the corpus

- **Treat `corpus/` as the source system.** Your Ingestion Copilot should crawl it as it would crawl the real
  drives and GitHub. Use `source_location` from the manifest as the asset's external identifier.
- **Don't read `gold/` in your pipeline.** It is for evaluation only.
- **The corpus is deliberately messy.** File names, folder names and formats vary the way they do in real
  shared drives. Part of the challenge is coping with that.

## Gold metadata format

Each `gold/metadata/<asset_id>.json` follows the three-block schema from the brief:

- **`common`**: asset ID, engagement reference (`er_number`), title, asset type, file name, location, owner,
  region, language, dates, `access_level`, `allowed_groups`, and lifecycle fields (`status`, `superseded_by`,
  `variant_of`, `duplicate_of`, `translation_of`, `supersedes`).
- **`business_context`**: industry, solution area, persona, asset purpose, customer, business problem, outcomes
  and technologies, as plain text. Industry runs from broad to specific, for example
  `Manufacturing > Automotive > Connected Vehicles`. Where the customer is confidential, `customer` is
  `"Confidential"`.
- **`asset_specific`**: attributes by type, for example slide count, page count and whether a PDF is scanned,
  or a repository's languages, frameworks, APIs called and databases.

Your own tags won't use exactly the same words. Decide how you match them to the gold values (exact,
normalised or semantic match) and explain the choice in your report.

## Relationships

`gold/relationships.csv` lists directed edges between asset IDs:

| Relationship | Meaning |
| --- | --- |
| REFERENCES | A deck that points to a code accelerator or case study |
| CASE_STUDY_OF | A case study that documents the engagement presented in a deck |
| IMPLEMENTS | A code repository that implements the solution presented in a deck |
| VARIANT_OF | A regional edition of a master deck |
| SUPERSEDES | A newer version that replaces an older asset |
| PRECEDES | Earlier material from the same pursuit |

Assets that share an `er_number` belong to the same engagement, whether or not an explicit edge exists.

## Queries

Each entry in `gold/queries.json` has:

- `query_id`, `user_id` and the natural-language `query`
- `expected_filters`: the filters a good decomposition would extract
- `relevant`: asset IDs with a graded relevance (3 = highly relevant, 2 = relevant, 1 = partially relevant).
  Any asset not listed counts as grade 0.
- `must_not_return`: assets the user is not permitted to see. Returning any of them is a permission leak.
- `no_match`: `true` when the corpus holds nothing that answers the query

Run each query **as the listed user**, applying that user's access groups from `users.csv`.

## Suggested metrics

- **Tagging:** accuracy per field (industry, solution area, persona, asset purpose); share of fields a reviewer
  would need to edit
- **Retrieval:** Recall@5 and nDCG@5 using the graded labels
- **Variety:** distinct asset types and purposes in the top 5; near-duplicates in the top 5 (assets linked by
  VARIANT_OF or DUPLICATE_OF)
- **Lineage:** precision and recall of the relationships shown on asset cards
- **Safety:** permission leaks (target: zero)

## Held-out evaluation

In the live review we will add a further batch of assets to the corpus and run a further set of queries. Your
pipeline must support **incremental ingestion**: new assets added to an existing catalog, not a rebuild from
scratch.
