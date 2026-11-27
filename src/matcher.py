"""Face-to-student matching and the green / amber / red decision."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import Config

GREEN, AMBER, RED = "green", "amber", "red"
NO_GALLERY_SCORE = -1.0
TOP_K = 3


@dataclass(frozen=True)
class Match:
    """Decision for one face. roll_no is None for red / unknown faces."""

    face_no: int                # 1-based number drawn on the photo
    status: str
    roll_no: str | None
    similarity: float
    margin: float               # lead over the best other student (inf if none)
    reason: str


def student_score(similarities: np.ndarray, agg: str) -> np.ndarray:
    """Aggregate a (faces x gallery vectors) block into one score per face."""
    if agg == "max":
        return similarities.max(axis=1)
    k = min(TOP_K, similarities.shape[1])
    return np.sort(similarities, axis=1)[:, -k:].mean(axis=1)


def similarity_matrix(
    faces: np.ndarray, gallery: dict[str, np.ndarray], rolls: list[str], agg: str
) -> np.ndarray:
    """S[i, j] = cosine similarity of face i to student j (vectors are unit length)."""
    scores = np.full((len(faces), len(rolls)), NO_GALLERY_SCORE, dtype=np.float32)
    for column, roll in enumerate(rolls):
        vectors = gallery.get(roll)
        if len(faces) and vectors is not None and len(vectors):
            scores[:, column] = student_score(faces @ vectors.T, agg)
    return scores


def assign(scores: np.ndarray, t_low: float, one_to_one: bool = True) -> dict[int, int]:
    """Map face index -> student index, only for pairs scoring at least t_low.

    With one_to_one, Hungarian assignment is used; pairs below t_low are zeroed
    first so weak scores (strangers) cannot distort the optimum.
    """
    if scores.size == 0:
        return {}
    eligible = scores >= t_low
    if one_to_one:
        weights = np.where(eligible, np.maximum(scores, 1e-6), 0.0)
        rows, cols = linear_sum_assignment(-weights)
    else:  # ablation: every face takes its own best student
        rows, cols = np.arange(scores.shape[0]), scores.argmax(axis=1)
    return {int(i): int(j) for i, j in zip(rows, cols) if eligible[i, j]}


def margin_over_others(row: np.ndarray, column: int) -> float:
    """Assigned score minus the best score of any other student."""
    others = np.delete(row, column)
    return float(row[column] - others.max()) if others.size else float("inf")


def decide(similarity: float, margin: float, quality_ok: bool, cfg: Config) -> tuple[str, str]:
    """Return (status, reason) for an assigned face."""
    if similarity < cfg.T_LOW:
        return RED, "below T_LOW"
    problems = []
    if similarity < cfg.T_HIGH:
        problems.append("below T_HIGH")
    if margin < cfg.MARGIN:
        problems.append("small margin")
    if not quality_ok:
        problems.append("low quality")
    return (AMBER, ", ".join(problems)) if problems else (GREEN, "confident")


def match_faces(
    scores: np.ndarray,
    rolls: list[str],
    quality_ok: list[bool],
    cfg: Config,
    one_to_one: bool = True,
) -> list[Match]:
    """Turn a similarity matrix into one Match per face."""
    pairs = assign(scores, cfg.T_LOW, one_to_one)
    matches = []
    for i in range(scores.shape[0]):
        best = float(scores[i].max()) if rolls else 0.0
        if i not in pairs:
            reason = "below T_LOW" if best < cfg.T_LOW else "unassigned"
            matches.append(Match(i + 1, RED, None, best, 0.0, reason))
            continue
        j = pairs[i]
        similarity = float(scores[i, j])
        margin = margin_over_others(scores[i], j)
        status, reason = decide(similarity, margin, quality_ok[i], cfg)
        matches.append(Match(i + 1, status, rolls[j], similarity, margin, reason))
    return matches


def absent_candidates(rolls: list[str], matches: list[Match]) -> list[str]:
    """Students with no green or amber face."""
    seen = {m.roll_no for m in matches if m.status in (GREEN, AMBER)}
    return [roll for roll in rolls if roll not in seen]
