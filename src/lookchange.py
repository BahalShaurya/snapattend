"""Feedback experiment: match score before and after one confirmed correction.

Real mode uses photos in data/feedback/<roll_no>/ taken after a look change:
the first (by name) is the correction, the others are probes.
Synthetic mode paints a beard-like patch and glasses onto selfies and is
clearly marked as such in the output.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .config import Config
from .face_engine import Face, FaceBackend
from .gallery import Gallery
from .identify import expected_roll
from .images import list_images, read_image
from .matcher import match_faces, similarity_matrix
from .quality import assess

BEARD_COLOUR, GLASSES_COLOUR = (25, 30, 40), (15, 15, 15)
BEARD_OPACITY = 0.85


def paint_look_change(image: np.ndarray, face: Face) -> np.ndarray:
    """Simulate a new beard and thick glasses using the five landmarks."""
    left_eye, right_eye, _, left_mouth, right_mouth = face.landmarks
    eye_gap = float(np.linalg.norm(right_eye - left_eye))
    mouth = (left_mouth + right_mouth) / 2
    overlay = image.copy()
    centre = (int(mouth[0]), int(mouth[1] + 0.35 * eye_gap))
    cv2.ellipse(overlay, centre, (int(0.85 * eye_gap), int(0.65 * eye_gap)),
                0, 0, 360, BEARD_COLOUR, -1)
    result = cv2.addWeighted(overlay, BEARD_OPACITY, image, 1 - BEARD_OPACITY, 0)
    thickness = max(int(0.08 * eye_gap), 1)
    for eye in (left_eye, right_eye):
        cv2.circle(result, (int(eye[0]), int(eye[1])), int(0.35 * eye_gap),
                   GLASSES_COLOUR, thickness)
    cv2.line(result, (int(left_eye[0] + 0.35 * eye_gap), int(left_eye[1])),
             (int(right_eye[0] - 0.35 * eye_gap), int(right_eye[1])),
             GLASSES_COLOUR, thickness)
    return result


def _largest(engine: FaceBackend, image: np.ndarray) -> Face | None:
    faces = engine.detect(image)
    return max(faces, key=lambda f: f.area) if faces else None


def _real_cases(cfg: Config, rolls: list[str], notes: list[str]):
    """Yield (roll, mode, correction image, [(probe name, probe image)])."""
    for roll in rolls:
        photos = list_images(cfg.path(cfg.data_dir) / "feedback" / roll)
        if len(photos) == 1:
            notes.append(f"Feedback: data/feedback/{roll} needs at least 2 photos.")
        if len(photos) >= 2:
            yield (roll, "real look change", read_image(photos[0]),
                   [(p.name, read_image(p)) for p in photos[1:]])


def _synthetic_cases(cfg: Config, engine: FaceBackend, rolls: list[str], notes: list[str]):
    selfies = list_images(cfg.path(cfg.data_dir) / "selfies")
    for roll in rolls:
        own = [p for p in selfies if expected_roll(p.name, rolls) == roll]
        altered = []
        for path in own[:2]:
            image = read_image(path)
            face = _largest(engine, image)
            if face is not None:
                altered.append((path.name, paint_look_change(image, face)))
        if not altered:
            notes.append(f"Feedback: no usable selfie for {roll}.")
        elif len(altered) == 2:
            yield roll, "SYNTHETIC change, two selfies", altered[0][1], altered[1:]
        else:
            name, image = altered[0]
            probe = cv2.convertScaleAbs(cv2.flip(image, 1), alpha=0.85, beta=10)
            notes.append(f"Feedback for {roll}: probe is derived from the correction "
                         "photo, so the 'after' score is optimistic.")
            yield roll, "SYNTHETIC change, same selfie (optimistic)", image, [(name, probe)]


def _score(cfg: Config, gallery: Gallery, rolls: list[str], image: np.ndarray,
           face: Face, roll: str) -> tuple[float, str, str]:
    """(similarity to own record, status, predicted roll) for one probe face."""
    scores = similarity_matrix(face.embedding[None, :], gallery.load(), rolls, cfg.gallery_agg)
    match = match_faces(scores, rolls, [assess(image, face, cfg).ok], cfg)[0]
    return float(scores[0, rolls.index(roll)]), match.status, match.roll_no or "unknown"


def feedback_experiment(
    cfg: Config, engine: FaceBackend, gallery: Gallery, synthetic: bool
) -> tuple[pd.DataFrame, list[str]]:
    """Run each case on the given (temporary) gallery."""
    rolls = sorted(gallery.load())
    notes: list[str] = []
    cases = list(_real_cases(cfg, rolls, notes))
    if not cases and synthetic:
        cases = list(_synthetic_cases(cfg, engine, rolls, notes))
    if not cases:
        notes.append("Feedback experiment skipped: add data/feedback/<roll_no>/ photos "
                     "or pass --synthetic-look-change.")
    rows = []
    for roll, mode, correction, probes in cases:
        taught = _largest(engine, correction)
        faces = [(name, image, _largest(engine, image)) for name, image in probes]
        if taught is None or any(face is None for _, _, face in faces):
            notes.append(f"Feedback for {roll}: a face was not detected, case skipped.")
            continue
        before = [_score(cfg, gallery, rolls, img, face, roll) for _, img, face in faces]
        update = gallery.add_confirmed(roll, taught.embedding, by="eval-feedback")
        for (name, image, face), old in zip(faces, before):
            new = _score(cfg, gallery, rolls, image, face, roll)
            rows.append({
                "roll_no": roll, "probe": name, "mode": mode,
                "before": old[0], "after": new[0], "change": new[0] - old[0],
                "status_before": old[1], "predicted_before": old[2],
                "status_after": new[1], "predicted_after": new[2],
                "gallery_update": update.reason,
            })
    return pd.DataFrame(rows), notes
