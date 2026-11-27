"""Pure evaluation maths (no model or file access)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ROWS = ("front", "middle", "back")


@dataclass(frozen=True)
class Counts:
    """Present / absent confusion counts."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(self.tp + other.tp, self.fp + other.fp,
                      self.fn + other.fn, self.tn + other.tn)

    @property
    def precision(self) -> float:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def far(self) -> float:
        """False accept rate: absent students wrongly marked present."""
        return _ratio(self.fp, self.fp + self.tn)

    def as_row(self) -> dict[str, float]:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn,
                "precision": self.precision, "recall": self.recall, "far": self.far}


def _ratio(top: int, bottom: int) -> float:
    """NaN (not zero) when the quantity is undefined."""
    return top / bottom if bottom else math.nan


def confusion(predicted: set[str], truth: dict[str, bool]) -> Counts:
    """Compare predicted-present students with ground truth for listed students."""
    tp = sum(present and roll in predicted for roll, present in truth.items())
    fp = sum(not present and roll in predicted for roll, present in truth.items())
    fn = sum(present and roll not in predicted for roll, present in truth.items())
    tn = sum(not present and roll not in predicted for roll, present in truth.items())
    return Counts(tp, fp, fn, tn)


def session_of(photo: str) -> str:
    """'s01_2.jpg' -> 's01'. A name without '_' is its own session."""
    stem = photo.rsplit(".", 1)[0]
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def row_of(y: float, height: int) -> str:
    """Thirds of the photo: top is the back row, bottom is the front row."""
    third = min(int(3 * y / height), 2)
    return ("back", "middle", "front")[third]


def match_labels(boxes: list[np.ndarray], points: list[tuple[float, float]]) -> dict[int, int]:
    """Map label index -> face index, one-to-one, by point-inside-box then distance."""
    pairs = []
    for i, (x, y) in enumerate(points):
        for j, (x0, y0, x1, y1) in enumerate(boxes):
            if x0 <= x <= x1 and y0 <= y <= y1:
                distance = math.hypot(x - (x0 + x1) / 2, y - (y0 + y1) / 2)
                pairs.append((distance, i, j))
    matched: dict[int, int] = {}
    used: set[int] = set()
    for _, i, j in sorted(pairs):
        if i not in matched and j not in used:
            matched[i] = j
            used.add(j)
    return matched


def suggest_t_high(
    thresholds: list[float], counts: list[Counts], target_far: float
) -> tuple[float | None, str]:
    """Middle of the best-recall plateau among thresholds meeting the FAR target."""
    if not counts or math.isnan(counts[0].far):
        return None, "no absent students in the data, so false accepts cannot be measured"
    if all(c.fp == 0 for c in counts):
        return None, ("no false accept occurred at any threshold; add photos with an absent "
                      "enrolled student and people who are not enrolled")
    safe = [(t, c) for t, c in zip(thresholds, counts)
            if c.far <= target_far and not math.isnan(c.recall)]
    if not safe:
        return None, f"no threshold keeps FAR <= {target_far}"
    best = max(c.recall for _, c in safe)
    if best == 0:
        return None, "every threshold meeting the FAR target has zero recall"
    plateau = [t for t, c in safe if c.recall == best]
    chosen = plateau[len(plateau) // 2]
    return round(chosen, 4), (
        f"middle of {plateau[0]:.2f}-{plateau[-1]:.2f}, where recall={best:.3f} "
        f"with FAR <= {target_far}"
    )


def suggest_t_low(
    genuine: list[float], keep: float, step: float, ceiling: float | None
) -> tuple[float | None, str]:
    """Highest step keeping at least `keep` of the labelled true-match scores."""
    if not genuine:
        return None, "needs face_labels.csv rows with enrolled roll numbers"
    ordered = np.sort(np.asarray(genuine))
    allowed_misses = int(math.floor((1 - keep) * len(ordered) + 1e-9))
    value = math.floor(float(ordered[allowed_misses]) / step + 1e-9) * step
    value = max(value, 0.0)
    reason = f"keeps >= {keep:.0%} of {len(ordered)} labelled true matches above it"
    if ceiling is not None and value > ceiling:
        value, reason = ceiling, reason + "; capped at suggested T_HIGH"
    return round(value, 4), reason
