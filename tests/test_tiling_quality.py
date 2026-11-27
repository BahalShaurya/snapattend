import numpy as np
import pytest

from src.quality import assess, pose_from_landmarks
from src.tiling import detect_tiled, make_tiles, nms
from conftest import TEMPLATE, make_face


@pytest.mark.parametrize("width, height", [(800, 600), (1600, 1600), (4000, 3000), (1601, 900)])
def test_tiles_cover_image_with_overlap(width, height):
    tiles = make_tiles(width, height, 1600, 0.25)
    covered = np.zeros((height, width), bool)
    for x0, y0, x1, y1 in tiles:
        assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
        covered[y0:y1, x0:x1] = True
    assert covered.all()
    if width <= 1600 and height <= 1600:
        assert len(tiles) == 1


def test_nms_keeps_higher_score(cfg):
    merged = nms([make_face(0, 0, score=0.6), make_face(5, 5, score=0.95),
                  make_face(400, 0, score=0.5)], 0.4)
    assert sorted(round(f.det_score, 2) for f in merged) == [0.5, 0.95]


def test_boxes_are_mapped_back_and_merged(cfg):
    """A locator that 'sees' fixed global faces from any crop."""
    truth = [(100, 100), (1350, 200), (2500, 1900)]
    image = np.zeros((2400, 3200, 3), np.uint8)
    image[..., 0] = (np.arange(3200) // 16)[None, :]
    image[..., 1] = (np.arange(2400) // 16)[:, None]

    def locate(crop, multi_scale=True):
        if multi_scale:
            return []  # the full-frame pass misses these small faces
        ox, oy = int(crop[0, 0, 0]) * 16, int(crop[0, 0, 1]) * 16
        height, width = crop.shape[:2]
        return [make_face(x - ox, y - oy, size=60) for x, y in truth
                if x >= ox and y >= oy and x + 60 <= ox + width and y + 60 <= oy + height]

    found = detect_tiled(image, locate, cfg.with_values(tile_size=1600, tile_overlap=0.25))
    assert sorted((int(f.bbox[0]), int(f.bbox[1])) for f in found) == truth


def test_frontal_face_passes_quality(cfg, noise_image):
    quality = assess(noise_image, make_face(50, 50, size=120), cfg)
    assert quality.ok, quality.reasons


@pytest.mark.parametrize("case, expected", [
    ("small", "small"), ("blurry", "blurry"), ("turned", "turned"), ("tilted", "tilted"),
])
def test_quality_flags(cfg, noise_image, case, expected):
    face, image = make_face(50, 50, size=120), noise_image
    if case == "small":
        face = make_face(50, 50, size=30)
    elif case == "blurry":
        image = np.full_like(noise_image, 128)
    else:
        points = face.landmarks.copy()
        if case == "turned":
            points[2, 0] += 40
        else:
            angle = np.radians(45)
            turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            points = ((points - points.mean(0)) @ turn.T + points.mean(0)).astype(np.float32)
        face = type(face)(face.bbox, face.det_score, points)
    assert expected in assess(image, face, cfg).reasons


def test_head_tilt_does_not_look_like_a_turn():
    angle = np.radians(25)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    yaw, roll, _ = pose_from_landmarks(TEMPLATE @ turn.T)
    assert yaw < 0.01 and roll == pytest.approx(25, abs=0.1)
