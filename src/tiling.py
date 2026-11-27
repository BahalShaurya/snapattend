"""Tiled detection so small faces at the back of a class are not lost."""
from __future__ import annotations

from typing import Callable

import numpy as np

from .config import Config
from .face_engine import Face

Tile = tuple[int, int, int, int]  # x0, y0, x1, y1


def axis_starts(length: int, tile: int, overlap: float) -> list[int]:
    """Start offsets covering one axis; the last tile ends at the image edge."""
    if length <= tile:
        return [0]
    step = max(1, int(round(tile * (1 - overlap))))
    starts = list(range(0, length - tile, step))
    return starts + [length - tile]


def make_tiles(width: int, height: int, tile: int, overlap: float) -> list[Tile]:
    """Overlapping tiles that together cover the whole image."""
    return [
        (x, y, min(x + tile, width), min(y + tile, height))
        for y in axis_starts(height, tile, overlap)
        for x in axis_starts(width, tile, overlap)
    ]


def cut_by_inner_edge(face: Face, tile: Tile, width: int, height: int, tol: int) -> bool:
    """True if a tile-local box touches a tile edge that is not the image edge."""
    x0, y0, x1, y1 = tile
    left, top, right, bottom = face.bbox
    return bool(
        (x0 > 0 and left <= tol)
        or (y0 > 0 and top <= tol)
        or (x1 < width and right >= (x1 - x0) - tol)
        or (y1 < height and bottom >= (y1 - y0) - tol)
    )


def iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Intersection over union of one box against many."""
    left_top = np.maximum(box[:2], others[:, :2])
    right_bottom = np.minimum(box[2:], others[:, 2:])
    inter = np.prod(np.clip(right_bottom - left_top, 0, None), axis=1)
    area = np.prod(box[2:] - box[:2])
    areas = np.prod(others[:, 2:] - others[:, :2], axis=1)
    return inter / np.maximum(area + areas - inter, 1e-9)


def nms(faces: list[Face], threshold: float) -> list[Face]:
    """Merge duplicates, keeping the face with the higher detection score."""
    kept: list[Face] = []
    for face in sorted(faces, key=lambda f: f.det_score, reverse=True):
        if not kept or iou(face.bbox, np.stack([k.bbox for k in kept])).max() <= threshold:
            kept.append(face)
    return kept


def detect_tiled(
    image: np.ndarray, locate: Callable[..., list[Face]], cfg: Config
) -> list[Face]:
    """Full-image pass (large faces) plus per-tile passes (small faces), merged."""
    height, width = image.shape[:2]
    faces = list(locate(image, multi_scale=True))
    tiles = make_tiles(width, height, cfg.tile_size, cfg.tile_overlap)
    if len(tiles) > 1:
        for tile in tiles:
            x0, y0, x1, y1 = tile
            for face in locate(image[y0:y1, x0:x1], multi_scale=False):
                if not cut_by_inner_edge(face, tile, width, height, cfg.tile_edge_px):
                    faces.append(face.shifted(x0, y0))
    return nms(faces, cfg.nms_iou)
