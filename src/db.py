"""SQLite schema and small query helpers."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

import numpy as np

EMBEDDING_DIM = 512

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    roll_no TEXT PRIMARY KEY,
    name    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    roll_no    TEXT NOT NULL REFERENCES students(roll_no),
    vector     BLOB NOT NULL,
    source     TEXT NOT NULL CHECK (source IN ('enrol', 'confirmed', 'auto')),
    locked     INTEGER NOT NULL CHECK (locked IN (0, 1)),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_embeddings_roll ON embeddings(roll_no);
CREATE TABLE IF NOT EXISTS attendance (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    date    TEXT NOT NULL,
    subject TEXT NOT NULL,
    roll_no TEXT NOT NULL REFERENCES students(roll_no),
    status  TEXT NOT NULL CHECK (status IN ('present', 'absent')),
    method  TEXT NOT NULL CHECK (method IN ('auto', 'confirmed', 'manual')),
    UNIQUE (date, subject, roll_no)
);
CREATE TABLE IF NOT EXISTS update_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    roll_no      TEXT NOT NULL,
    embedding_id INTEGER NOT NULL,
    action       TEXT NOT NULL CHECK (action IN ('add', 'evict')),
    by           TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
"""


def now() -> str:
    """Current local time as an ISO string."""
    return datetime.now().isoformat(timespec="seconds")


def connect(path: Path | str) -> sqlite3.Connection:
    """Open the database (creating folders and tables when needed)."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


@contextmanager
def open_db(path: Path | str) -> Iterator[sqlite3.Connection]:
    """Connection that is always closed (Windows keeps open files locked)."""
    conn = connect(path)
    try:
        yield conn
    finally:
        conn.close()


def to_blob(vector: np.ndarray) -> bytes:
    """L2-normalise a 512-d vector and pack it as float32 bytes."""
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    if array.size != EMBEDDING_DIM:
        raise ValueError(f"Embedding must have {EMBEDDING_DIM} values, got {array.size}")
    norm = float(np.linalg.norm(array))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Embedding must be finite and non-zero")
    return (array / norm).astype(np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    """Unpack float32 bytes into a vector."""
    return np.frombuffer(blob, dtype=np.float32).copy()


def upsert_student(conn: sqlite3.Connection, roll_no: str, name: str) -> None:
    """Insert a student or update the name."""
    with conn:
        conn.execute(
            "INSERT INTO students (roll_no, name) VALUES (?, ?) "
            "ON CONFLICT(roll_no) DO UPDATE SET name = excluded.name",
            (roll_no, name),
        )


def student_names(conn: sqlite3.Connection) -> dict[str, str]:
    """Map roll_no -> name, ordered by roll number."""
    rows = conn.execute("SELECT roll_no, name FROM students ORDER BY roll_no")
    return {row["roll_no"]: row["name"] for row in rows}


def embedding_rows(conn: sqlite3.Connection, roll_no: str) -> list[sqlite3.Row]:
    """All embeddings of one student, oldest first."""
    return conn.execute(
        "SELECT * FROM embeddings WHERE roll_no = ? ORDER BY id", (roll_no,)
    ).fetchall()


def insert_embedding(
    conn: sqlite3.Connection, roll_no: str, vector: np.ndarray, source: str, locked: bool
) -> int:
    """Insert one embedding and return its id (caller manages the transaction)."""
    cursor = conn.execute(
        "INSERT INTO embeddings (roll_no, vector, source, locked, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (roll_no, to_blob(vector), source, int(locked), now()),
    )
    return int(cursor.lastrowid)


def log_update(
    conn: sqlite3.Connection, roll_no: str, embedding_id: int, action: str, by: str
) -> None:
    """Record a gallery add or evict (caller manages the transaction)."""
    conn.execute(
        "INSERT INTO update_log (roll_no, embedding_id, action, by, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (roll_no, embedding_id, action, by, now()),
    )
