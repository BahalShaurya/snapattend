"""Per-student face gallery: load, add, cap and log. No model retraining."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np

from . import db
from .config import Config


@dataclass(frozen=True)
class AddResult:
    added: bool
    reason: str
    embedding_id: int | None = None
    evicted_id: int | None = None


def most_redundant(candidates: list[int], vectors: np.ndarray) -> int:
    """Index (from candidates) with the highest mean similarity to all others."""
    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, 0.0)
    return max(candidates, key=lambda i: float(similarity[i].sum()))


class Gallery:
    """Gallery rules on top of the embeddings table."""

    def __init__(self, conn: sqlite3.Connection, cfg: Config) -> None:
        self.conn = conn
        self.cfg = cfg

    def load(self) -> dict[str, np.ndarray]:
        """roll_no -> (n x 512) matrix, for every student with embeddings."""
        grouped: dict[str, list[np.ndarray]] = {}
        for row in self.conn.execute("SELECT roll_no, vector FROM embeddings ORDER BY id"):
            grouped.setdefault(row["roll_no"], []).append(db.from_blob(row["vector"]))
        return {roll: np.stack(vectors) for roll, vectors in grouped.items()}

    def add_enrolment(self, roll_no: str, embedding: np.ndarray) -> AddResult:
        """Store a locked enrolment embedding (never evicted)."""
        return self._add(roll_no, embedding, source="enrol", locked=True, by="enrolment")

    def add_confirmed(
        self, roll_no: str, embedding: np.ndarray, by: str = "teacher"
    ) -> AddResult:
        """Store a face the teacher confirmed."""
        return self._add(roll_no, embedding, source="confirmed", locked=False, by=by)

    def add_auto(
        self, roll_no: str, embedding: np.ndarray, similarity: float, quality_ok: bool
    ) -> AddResult:
        """Store an unreviewed face only when auto_update allows it."""
        needed = self.cfg.T_HIGH + self.cfg.auto_update_extra_margin
        if not self.cfg.auto_update:
            return AddResult(False, "auto_update is off")
        if similarity < needed:
            return AddResult(False, f"similarity below {needed:.2f}")
        if not quality_ok:
            return AddResult(False, "low quality")
        return self._add(roll_no, embedding, source="auto", locked=False, by="auto")

    def _add(
        self, roll_no: str, embedding: np.ndarray, source: str, locked: bool, by: str
    ) -> AddResult:
        vector = db.from_blob(db.to_blob(embedding))  # validated and normalised
        with self.conn:
            rows = db.embedding_rows(self.conn, roll_no)
            stored = [db.from_blob(row["vector"]) for row in rows]
            if stored and float(np.max(np.stack(stored) @ vector)) >= self.cfg.dup_sim:
                return AddResult(False, "near-identical to an existing embedding")
            evicted = None
            if not locked:
                if self.cfg.rolling_slots == 0:
                    return AddResult(False, "rolling_slots is 0")
                evicted = self._make_room(roll_no, rows, stored, vector, by)
            new_id = db.insert_embedding(self.conn, roll_no, vector, source, locked)
            db.log_update(self.conn, roll_no, new_id, "add", by)
        return AddResult(True, "added", new_id, evicted)

    def _make_room(
        self,
        roll_no: str,
        rows: list[sqlite3.Row],
        stored: list[np.ndarray],
        incoming: np.ndarray,
        by: str,
    ) -> int | None:
        """Evict rolling embeddings until one slot is free; locked rows are safe."""
        rows, stored = list(rows), list(stored)
        last_evicted = None
        while True:
            rolling = [i for i, row in enumerate(rows) if not row["locked"]]
            if len(rolling) < self.cfg.rolling_slots:
                return last_evicted
            if self.cfg.evict_policy == "oldest":
                victim = rolling[0]
            else:
                victim = most_redundant(rolling, np.stack(stored + [incoming]))
            last_evicted = int(rows[victim]["id"])
            self.conn.execute("DELETE FROM embeddings WHERE id = ?", (last_evicted,))
            db.log_update(self.conn, roll_no, last_evicted, "evict", by)
            del rows[victim], stored[victim]

    def summary(self) -> list[dict[str, object]]:
        """Embedding counts per student, for display."""
        rows = self.conn.execute(
            """SELECT s.roll_no, s.name,
                      COALESCE(SUM(e.source = 'enrol'), 0)     AS enrol,
                      COALESCE(SUM(e.source = 'confirmed'), 0) AS confirmed,
                      COALESCE(SUM(e.source = 'auto'), 0)      AS auto
               FROM students s LEFT JOIN embeddings e ON e.roll_no = s.roll_no
               GROUP BY s.roll_no, s.name ORDER BY s.roll_no"""
        )
        return [dict(row) for row in rows]
