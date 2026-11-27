"""Per-face quality checks: size, blur and rough head pose."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import Config
from .face_engine import Face

BLUR_REFERENCE_PX = 112  # faces are resized so blur scores are comparable


@dataclass(frozen=True)
class Quality:
    width_px: float
    blur: float
    yaw: float
    roll_deg: float
    pitch: float
    reasons: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.reasons


def blur_score(image: np.ndarray, bbox: np.ndarray) -> float:
    """Variance of the Laplacian of the face crop (low means blurry)."""
    height, width = image.shape[:2]
    x0, y0 = max(int(bbox[0]), 0), max(int(bbox[1]), 0)
    x1, y1 = min(int(np.ceil(bbox[2])), width), min(int(np.ceil(bbox[3])), height)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return 0.0
    gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (BLUR_REFERENCE_PX, BLUR_REFERENCE_PX), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def pose_from_landmarks(landmarks: np.ndarray) -> tuple[float, float, float]:
    """Return (yaw proxy, roll in degrees, pitch proxy) from the 5 landmarks."""
    left_eye, right_eye, nose = landmarks[0], landmarks[1], landmarks[2]
    mouth = (landmarks[3] + landmarks[4]) / 2
    eye_vector = right_eye - left_eye
    eye_distance = float(np.linalg.norm(eye_vector))
    if eye_distance < 1e-6:
        return 1.0, 0.0, 0.0
    # Axes aligned with the face, so a tilted head does not look turned.
    across = eye_vector / eye_distance
    down = np.array([-across[1], across[0]])
    eye_mid = (left_eye + right_eye) / 2
    yaw = abs(float(np.dot(nose - eye_mid, across))) / eye_distance
    roll = float(np.degrees(np.arctan2(eye_vector[1], eye_vector[0])))
    mouth_drop = float(np.dot(mouth - eye_mid, down))
    pitch = float(np.dot(nose - eye_mid, down)) / mouth_drop if abs(mouth_drop) > 1e-6 else 0.0
    return yaw, roll, pitch


def assess(image: np.ndarray, face: Face, cfg: Config) -> Quality:
    """Collect the measurements and list every check that fails."""
    blur = blur_score(image, face.bbox)
    yaw, roll, pitch = pose_from_landmarks(face.landmarks)
    checks = [
        (face.width < cfg.min_face_px, "small"),
        (blur < cfg.blur_min_var, "blurry"),
        (yaw > cfg.max_yaw, "turned"),
        (abs(roll) > cfg.max_roll_deg, "tilted"),
        (not cfg.pitch_min <= pitch <= cfg.pitch_max, "looking up/down"),
    ]
    reasons = tuple(label for failed, label in checks if failed)
    return Quality(face.width, blur, yaw, roll, pitch, reasons)
