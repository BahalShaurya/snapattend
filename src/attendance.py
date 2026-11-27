"""Apply the teacher's review, save attendance and export reports."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

import pandas as pd

from . import db
from .config import Config
from .gallery import AddResult, Gallery
from .matcher import AMBER, GREEN, Match
from .pipeline import Detection

UNKNOWN = "__unknown__"          # face is not an enrolled student
NOT_VISIBLE = "__not_visible__"  # student is present but has no usable face
PRESENT, ABSENT = "present", "absent"


@dataclass(frozen=True)
class Record:
    roll_no: str
    status: str
    method: str


@dataclass
class ReviewOutcome:
    records: list[Record] = field(default_factory=list)
    confirmed: list[tuple[int, str]] = field(default_factory=list)  # (face_no, roll)
    automatic: list[tuple[int, str]] = field(default_factory=list)  # untouched greens
    errors: list[str] = field(default_factory=list)


def resolve_review(
    rolls: list[str],
    matches: list[Match],
    face_choices: dict[int, str | None],
    claims: dict[str, int | str | None],
) -> ReviewOutcome:
    """Combine automatic matches with the teacher's choices.

    face_choices: face_no -> roll_no, UNKNOWN, or None (not touched).
    claims: absent roll_no -> face_no, NOT_VISIBLE, or None.
    Only faces the teacher explicitly picked count as confirmed.
    """
    outcome = ReviewOutcome()
    faces = {m.face_no: m for m in matches}
    auto = {m.face_no: m.roll_no for m in matches if m.status == GREEN}
    confirmed: dict[int, str] = {}
    rejected: set[str] = set()

    claimed_faces: dict[int, str] = {}
    for roll, claim in claims.items():
        if isinstance(claim, int):
            if claim not in faces:
                outcome.errors.append(f"{roll}: face #{claim} does not exist")
            elif claim in claimed_faces:
                outcome.errors.append(
                    f"Face #{claim} is claimed by both {claimed_faces[claim]} and {roll}"
                )
            else:
                claimed_faces[claim] = roll

    for face_no, match in faces.items():
        choice = face_choices.get(face_no)
        claimant = claimed_faces.get(face_no)
        if claimant and choice not in (None, claimant):
            outcome.errors.append(
                f"Face #{face_no} has two different decisions (dropdown and claim)"
            )
            continue
        final = claimant or choice
        if final is None:
            if match.status == AMBER:
                outcome.errors.append(f"Face #{face_no} is amber: choose a student or 'unknown'")
            continue
        if face_no in auto and auto[face_no] != final:
            rejected.add(auto.pop(face_no))
        if final != UNKNOWN:
            auto.pop(face_no, None)
            confirmed[face_no] = final

    chosen = list(confirmed.values())
    for roll in sorted({r for r in chosen if chosen.count(r) > 1}):
        outcome.errors.append(f"{roll} is assigned to more than one face")
    # A teacher's choice overrides an automatic match of the same student.
    auto = {face: roll for face, roll in auto.items() if roll not in chosen}

    manual = {roll for roll, claim in claims.items() if claim == NOT_VISIBLE}
    outcome.confirmed = sorted(confirmed.items())
    outcome.automatic = sorted(auto.items())
    for roll in rolls:
        if roll in chosen:
            outcome.records.append(Record(roll, PRESENT, "confirmed"))
        elif roll in auto.values():
            outcome.records.append(Record(roll, PRESENT, "auto"))
        elif roll in manual:
            outcome.records.append(Record(roll, PRESENT, "manual"))
        else:
            method = "manual" if roll in rejected else "auto"
            outcome.records.append(Record(roll, ABSENT, method))
    return outcome


def claim_candidates(
    absent: list[str], matches: list[Match], face_choices: dict[int, str | None]
) -> list[str]:
    """Absent candidates, plus students whose amber suggestion the teacher changed."""
    dropped = {
        m.roll_no for m in matches
        if m.status == AMBER and face_choices.get(m.face_no) not in (None, m.roll_no)
    }
    dropped -= set(face_choices.values())
    return absent + sorted(r for r in dropped if r and r not in absent)


def save_attendance(
    conn: sqlite3.Connection, date: str, subject: str, records: list[Record]
) -> None:
    """Replace the attendance of one (date, subject) session."""
    with conn:
        conn.execute("DELETE FROM attendance WHERE date = ? AND subject = ?", (date, subject))
        conn.executemany(
            "INSERT INTO attendance (date, subject, roll_no, status, method) "
            "VALUES (?, ?, ?, ?, ?)",
            [(date, subject, r.roll_no, r.status, r.method) for r in records],
        )


def session_exists(conn: sqlite3.Connection, date: str, subject: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM attendance WHERE date = ? AND subject = ? LIMIT 1", (date, subject)
    ).fetchone()
    return row is not None


def confirm_session(
    conn: sqlite3.Connection,
    cfg: Config,
    date: str,
    subject: str,
    detection: Detection,
    matches: list[Match],
    outcome: ReviewOutcome,
) -> list[tuple[int, str, AddResult]]:
    """Save attendance, then update the gallery. Returns what happened per face."""
    if outcome.errors:
        raise ValueError("Review has unresolved problems: " + "; ".join(outcome.errors))
    if not subject.strip():
        raise ValueError("Subject is required")
    save_attendance(conn, date, subject.strip(), outcome.records)
    gallery = Gallery(conn, cfg)
    updates = []
    for face_no, roll in outcome.confirmed:
        embedding = detection.faces[face_no - 1].embedding
        updates.append((face_no, roll, gallery.add_confirmed(roll, embedding)))
    for face_no, roll in outcome.automatic:
        result = gallery.add_auto(
            roll,
            detection.faces[face_no - 1].embedding,
            matches[face_no - 1].similarity,
            detection.qualities[face_no - 1].ok,
        )
        updates.append((face_no, roll, result))
    return updates


def fetch_attendance(conn: sqlite3.Connection, subject: str | None = None) -> pd.DataFrame:
    """Attendance rows joined with student names."""
    query = (
        "SELECT a.date, a.subject, a.roll_no, s.name, a.status, a.method "
        "FROM attendance a JOIN students s ON s.roll_no = a.roll_no"
    )
    params: tuple[str, ...] = ()
    if subject:
        query, params = query + " WHERE a.subject = ?", (subject,)
    query += " ORDER BY a.date, a.subject, a.roll_no"
    return pd.read_sql_query(query, conn, params=params)


def student_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Sessions attended and attendance percentage per student."""
    columns = ["roll_no", "name", "present", "sessions", "attendance_pct"]
    if table.empty:
        return pd.DataFrame(columns=columns)
    flagged = table.assign(is_present=table["status"].eq(PRESENT))
    summary = (
        flagged.groupby(["roll_no", "name"], as_index=False)
        .agg(present=("is_present", "sum"), sessions=("is_present", "size"))
    )
    summary["attendance_pct"] = (100 * summary["present"] / summary["sessions"]).round(1)
    return summary[columns]


def to_csv_bytes(table: pd.DataFrame) -> bytes:
    """CSV with a BOM so Excel reads names correctly."""
    return table.to_csv(index=False).encode("utf-8-sig")
