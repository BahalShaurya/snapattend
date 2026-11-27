"""Draw numbered, colour-coded face boxes."""
from __future__ import annotations

import cv2
import numpy as np

from .face_engine import Face
from .matcher import AMBER, GREEN, RED, Match

COLOURS_BGR = {GREEN: (60, 170, 40), AMBER: (0, 170, 255), RED: (40, 40, 220)}
REFERENCE_WIDTH = 1200  # line and text size scale with image width


def draw(image: np.ndarray, faces: list[Face], matches: list[Match]) -> np.ndarray:
    """Return a copy of the image with a box and label per face."""
    canvas = image.copy()
    scale = max(image.shape[1] / REFERENCE_WIDTH, 0.6)
    thickness = max(int(round(2 * scale)), 1)
    for face, match in zip(faces, matches):
        colour = COLOURS_BGR[match.status]
        x0, y0, x1, y1 = (int(v) for v in face.bbox)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), colour, thickness)
        label = f"#{match.face_no}"
        if match.roll_no:
            label += f" {match.roll_no} {match.similarity:.2f}"
        font, size = cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale
        (text_w, text_h), base = cv2.getTextSize(label, font, size, thickness)
        top = max(y0 - text_h - base - 2, 0)
        cv2.rectangle(canvas, (x0, top), (x0 + text_w + 4, top + text_h + base + 2), colour, -1)
        cv2.putText(canvas, label, (x0 + 2, top + text_h + 1), font, size,
                    (255, 255, 255), thickness, cv2.LINE_AA)
    return canvas
