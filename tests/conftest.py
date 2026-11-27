"""Shared fixtures: synthetic embeddings and a fake face engine (no model needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import db  # noqa: E402
from src.config import load_config  # noqa: E402
from src.face_engine import Face  # noqa: E402

# Frontal 5-point layout inside a unit box (x, y).
TEMPLATE = np.array([[.32, .38], [.68, .38], [.50, .56], [.36, .74], [.64, .74]], np.float32)


def unit(*components: float) -> np.ndarray:
    """512-d unit vector with the given leading components."""
    vector = np.zeros(512, np.float32)
    vector[: len(components)] = components
    return vector / np.linalg.norm(vector)


def axis(index: int) -> np.ndarray:
    vector = np.zeros(512, np.float32)
    vector[index] = 1.0
    return vector


def at_similarity(base: int, similarity: float, other: int) -> np.ndarray:
    """Unit vector whose cosine with axis(base) equals `similarity`."""
    return similarity * axis(base) + float(np.sqrt(1 - similarity**2)) * axis(other)


def make_face(x: float, y: float, size: float = 100, score: float = 0.9,
              embedding: np.ndarray | None = None) -> Face:
    bbox = np.array([x, y, x + size, y + size], np.float32)
    return Face(bbox, score, TEMPLATE * size + np.array([x, y], np.float32), embedding)


class FakeEngine:
    """Returns preset faces; `embed` looks vectors up by the box's top-left corner."""

    def __init__(self, faces: list[Face]) -> None:
        self.faces = faces

    def locate(self, image, multi_scale: bool = True) -> list[Face]:
        return [Face(f.bbox, f.det_score, f.landmarks) for f in self.faces]

    def embed(self, image, faces):
        lookup = {tuple(f.bbox[:2]): f.embedding for f in self.faces}
        return [Face(f.bbox, f.det_score, f.landmarks, lookup[tuple(f.bbox[:2])])
                for f in faces]

    def detect(self, image):
        return self.embed(image, self.locate(image))


@pytest.fixture
def cfg(tmp_path):
    base = load_config()
    return base.with_values(
        root=tmp_path, T_HIGH=0.45, T_LOW=0.30, MARGIN=0.05, gallery_agg="max",
        rolling_slots=3, dup_sim=0.98, evict_policy="redundant", auto_update=False,
        auto_update_extra_margin=0.10, blur_min_var=40.0, min_face_px=40,
    )


@pytest.fixture
def conn():
    connection = db.connect(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def noise_image():
    """Sharp random image so the blur check passes."""
    return np.random.default_rng(0).integers(0, 255, (600, 900, 3), np.uint8)
