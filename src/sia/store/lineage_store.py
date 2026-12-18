"""Typed lineage relationship queries and ER-number co-engagement lookups."""

from __future__ import annotations

import sqlite3
from collections import deque

from sia.schemas import AssetRelationship


class LineageStore:
    """Persists and traverses directed lineage edges between assets."""

    @staticmethod
    def ensure_schema(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS relationships (
                source_id TEXT NOT NULL,
                relationship TEXT NOT NULL,
                target_id TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 1.0,
                rationale TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                PRIMARY KEY (source_id, relationship, target_id)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_rel_source ON relationships(source_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_rel_target ON relationships(target_id)")

    @staticmethod
    def upsert(conn: sqlite3.Connection, edges: list[AssetRelationship]) -> None:
        for edge in edges:
            conn.execute(
                """
                INSERT INTO relationships (
                    source_id, relationship, target_id, confidence, rationale, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id, relationship, target_id) DO UPDATE SET
                    confidence = excluded.confidence,
                    rationale = excluded.rationale
                """,
                (
                    edge.source_id,
                    edge.relationship,
                    edge.target_id,
                    edge.confidence,
                    edge.rationale,
                    edge.created_at,
                ),
            )

    @staticmethod
    def list_edges_for_asset(conn: sqlite3.Connection, asset_id: str) -> list[AssetRelationship]:
        rows = conn.execute(
            "SELECT * FROM relationships WHERE source_id = ? OR target_id = ?",
            (asset_id, asset_id),
        ).fetchall()
        return [
            AssetRelationship(
                source_id=str(r["source_id"]),
                relationship=r["relationship"],
                target_id=str(r["target_id"]),
                confidence=float(r["confidence"]),
                rationale=str(r["rationale"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    @staticmethod
    def list_all_edges(conn: sqlite3.Connection) -> list[AssetRelationship]:
        rows = conn.execute("SELECT * FROM relationships").fetchall()
        return [
            AssetRelationship(
                source_id=str(r["source_id"]),
                relationship=r["relationship"],
                target_id=str(r["target_id"]),
                confidence=float(r["confidence"]),
                rationale=str(r["rationale"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    @staticmethod
    def get_variant_cluster_ids(conn: sqlite3.Connection, asset_id: str) -> set[str]:
        """Return connected component of `VARIANT_OF` / `DUPLICATE_OF` peers for `asset_id`."""
        visited: set[str] = {asset_id}
        queue: deque[str] = deque([asset_id])
        while queue:
            cur = queue.popleft()
            rows = conn.execute(
                """
                SELECT source_id, target_id FROM relationships
                WHERE relationship IN ('VARIANT_OF', 'DUPLICATE_OF')
                  AND (source_id = ? OR target_id = ?)
                """,
                (cur, cur),
            ).fetchall()
            for row in rows:
                for nxt in (str(row["source_id"]), str(row["target_id"])):
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
        return visited
