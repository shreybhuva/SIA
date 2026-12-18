"""Dense vector persistence in SQLite BLOBs with NumPy cosine similarity search."""

from __future__ import annotations

import sqlite3

import numpy as np

from sia.schemas import utc_now_iso


class EmbeddingDimensionMismatchError(RuntimeError):
    """Raised when stored vector model/dimensions conflict with the active EmbedPort."""


class VectorIndex:
    """Stores and searches float32 embeddings inside SQLite."""

    @staticmethod
    def ensure_schema(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                asset_id TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                dimensions INTEGER NOT NULL,
                vector_blob BLOB NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

    @staticmethod
    def upsert(
        conn: sqlite3.Connection,
        *,
        asset_id: str,
        model_id: str,
        vector: list[float],
    ) -> None:
        arr = np.asarray(vector, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("Embedding vector must be a non-empty 1D sequence.")
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        conn.execute(
            """
            INSERT INTO embeddings (asset_id, model_id, dimensions, vector_blob, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(asset_id) DO UPDATE SET
                model_id = excluded.model_id,
                dimensions = excluded.dimensions,
                vector_blob = excluded.vector_blob,
                updated_at = excluded.updated_at
            """,
            (asset_id, model_id, int(arr.size), arr.tobytes(), utc_now_iso()),
        )

    @staticmethod
    def delete(conn: sqlite3.Connection, asset_id: str) -> None:
        conn.execute("DELETE FROM embeddings WHERE asset_id = ?", (asset_id,))

    @staticmethod
    def stored_model_counts(conn: sqlite3.Connection) -> dict[tuple[str, int], int]:
        rows = conn.execute(
            "SELECT model_id, dimensions, COUNT(*) AS cnt "
            "FROM embeddings GROUP BY model_id, dimensions"
        ).fetchall()
        return {(str(r["model_id"]), int(r["dimensions"])): int(r["cnt"]) for r in rows}

    @staticmethod
    def search(
        conn: sqlite3.Connection,
        query_vector: list[float],
        *,
        expected_model_id: str | None = None,
        allowed_ids: set[str],
        top_k: int = 25,
    ) -> list[tuple[str, float]]:
        """Compute exact cosine similarity against `allowed_ids`."""
        if not allowed_ids:
            return []
        q_arr = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm == 0.0:
            return []
        q_arr = q_arr / q_norm

        placeholders = ",".join("?" for _ in allowed_ids)
        rows = conn.execute(
            f"SELECT asset_id, model_id, dimensions, vector_blob FROM embeddings "
            f"WHERE asset_id IN ({placeholders})",
            sorted(allowed_ids),
        ).fetchall()
        if not rows:
            return []

        ids: list[str] = []
        vectors: list[np.ndarray] = []
        for row in rows:
            dims = int(row["dimensions"])
            stored_model = str(row["model_id"])
            if dims != int(q_arr.size):
                raise EmbeddingDimensionMismatchError(
                    f"Stored embedding for {row['asset_id']} uses '{stored_model}' ({dims}-dim), "
                    f"but active query vector is {q_arr.size}-dim. Run `sia reindex-embeddings`."
                )
            if expected_model_id and stored_model != expected_model_id:
                raise EmbeddingDimensionMismatchError(
                    f"Stored embedding for {row['asset_id']} uses '{stored_model}', "
                    f"but active model is '{expected_model_id}'. Run `sia reindex-embeddings`."
                )
            ids.append(str(row["asset_id"]))
            vectors.append(np.frombuffer(row["vector_blob"], dtype=np.float32))

        matrix = np.vstack(vectors)
        sims = matrix @ q_arr
        order = np.argsort(-sims)[:top_k]
        return [(ids[int(idx)], round(float(sims[int(idx)]), 6)) for idx in order]
