"""SQLite FTS5 lexical indexing and sanitized BM25 search."""

from __future__ import annotations

import re
import sqlite3

from sia.schemas import AssetRecord


def build_fts_document(asset: AssetRecord) -> tuple[str, ...]:
    """Flatten 3-block asset fields into indexed FTS5 column values."""
    c = asset.common
    b = asset.business_context
    return (
        asset.asset_id,
        c.er_number or "",
        c.title,
        " ; ".join(b.industry),
        " ; ".join(b.solution_area),
        " ; ".join(b.persona),
        b.asset_purpose,
        b.customer or "",
        b.business_problem,
        " ; ".join(b.outcomes),
        " ; ".join(b.technology),
        asset.compact_summary,
    )


def sanitize_fts_query(raw_query: str) -> str:
    """Convert arbitrary user text into a safe FTS5 MATCH expression."""
    # Extract alphanumeric tokens (keeping ER-XXXX intact as quoted phrase or token pair).
    raw_tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", raw_query)
    if not raw_tokens:
        return ""
    safe_terms: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        cleaned = tok.replace('"', "")
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        # Quote hyphenated tokens (like ER-2041) because '-' is an FTS5 column operator.
        safe_terms.append(f'"{cleaned}"')
    return " OR ".join(safe_terms)


class FTSIndex:
    """Manages SQLite FTS5 full-text indexing and pre-filtered BM25 ranking."""

    @staticmethod
    def ensure_schema(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS assets_fts USING fts5(
                asset_id UNINDEXED,
                er_number,
                title,
                industry,
                solution_area,
                persona,
                asset_purpose,
                customer,
                business_problem,
                outcomes,
                technology,
                compact_summary
            )
            """
        )

    @staticmethod
    def upsert(conn: sqlite3.Connection, asset: AssetRecord) -> None:
        """Replace FTS5 entry for `asset.asset_id`."""
        conn.execute("DELETE FROM assets_fts WHERE asset_id = ?", (asset.asset_id,))
        conn.execute(
            """
            INSERT INTO assets_fts (
                asset_id, er_number, title, industry, solution_area, persona,
                asset_purpose, customer, business_problem, outcomes, technology, compact_summary
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            build_fts_document(asset),
        )

    @staticmethod
    def delete(conn: sqlite3.Connection, asset_id: str) -> None:
        conn.execute("DELETE FROM assets_fts WHERE asset_id = ?", (asset_id,))

    @staticmethod
    def search(
        conn: sqlite3.Connection,
        query: str,
        *,
        allowed_ids: set[str],
        top_k: int = 25,
    ) -> list[tuple[str, float]]:
        """Run BM25 search restricted to `allowed_ids` and return normalized `[0, 1]` scores."""
        if not allowed_ids:
            return []
        fts_expr = sanitize_fts_query(query)
        if not fts_expr:
            return []

        placeholders = ",".join("?" for _ in allowed_ids)
        sql = (
            "SELECT asset_id, bm25(assets_fts, 0.0, 4.0, 3.0, 2.5, 2.5, 1.5, 1.5, 2.0, 2.0, 1.5, "
            "2.0, 1.0) AS rank_score "
            f"FROM assets_fts WHERE assets_fts MATCH ? AND asset_id IN ({placeholders}) "
            "ORDER BY rank_score ASC LIMIT ?"
        )
        params: list[object] = [fts_expr, *sorted(allowed_ids), top_k]
        rows = conn.execute(sql, params).fetchall()
        if not rows:
            return []

        # SQLite bm25() returns negative values where more negative = stronger match.
        magnitudes = [max(0.0, -float(r["rank_score"])) for r in rows]
        best = max(magnitudes) or 1.0
        return [
            (str(r["asset_id"]), round(mag / best, 6))
            for r, mag in zip(rows, magnitudes, strict=True)
        ]
