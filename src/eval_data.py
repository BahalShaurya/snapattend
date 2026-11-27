"""Read ground truth and face labels, and create templates to fill in."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import annotate
from .config import Config
from .face_engine import FaceBackend
from .images import list_images, read_image, save_image
from .matcher import RED, Match
from .pipeline import find_faces

UNKNOWN_LABEL = "unknown"  # a face that belongs to nobody enrolled
LABEL_COLUMNS = ["photo", "face_no", "x", "y", "roll_no"]
TRUTH_COLUMNS = ["photo", "roll_no", "present"]


@dataclass(frozen=True)
class FaceLabel:
    x: float
    y: float
    roll_no: str


def _read_csv(path: Path, required: list[str]) -> pd.DataFrame:
    table = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
    return table.apply(lambda column: column.str.strip())


def load_ground_truth(path: Path) -> dict[str, dict[str, bool]]:
    """photo -> {roll_no: present}."""
    if not path.is_file():
        raise ValueError(f"{path} not found. Run: python eval.py --make-labels")
    truth: dict[str, dict[str, bool]] = {}
    for row in _read_csv(path, TRUTH_COLUMNS).itertuples():
        if row.present not in ("0", "1"):
            raise ValueError(
                f"{path.name}: present must be 0 or 1 for {row.photo} / {row.roll_no}"
            )
        photo = truth.setdefault(row.photo, {})
        if row.roll_no in photo:
            raise ValueError(f"{path.name}: duplicate row {row.photo} / {row.roll_no}")
        photo[row.roll_no] = row.present == "1"
    if not truth:
        raise ValueError(f"{path.name} has no rows")
    return truth


def load_face_labels(path: Path) -> dict[str, list[FaceLabel]]:
    """photo -> labelled faces. Rows with an empty roll_no are ignored."""
    if not path.is_file():
        return {}
    labels: dict[str, list[FaceLabel]] = {}
    for row in _read_csv(path, ["photo", "x", "y", "roll_no"]).itertuples():
        if not row.roll_no:
            continue
        try:
            label = FaceLabel(float(row.x), float(row.y), row.roll_no)
        except ValueError as error:
            raise ValueError(f"{path.name}: bad x/y for {row.photo}") from error
        labels.setdefault(row.photo, []).append(label)
    return labels


def make_templates(
    cfg: Config, engine: FaceBackend, rolls: list[str], force: bool = False
) -> list[str]:
    """Create numbered face images plus CSV rows for the user to fill in.

    Rows already present for a photo are kept unless force is True.
    """
    data_dir = cfg.path(cfg.data_dir)
    photos = list_images(data_dir / "test_photos")
    if not photos:
        raise ValueError(f"No photos in {data_dir / 'test_photos'}")
    helper_dir = cfg.path(cfg.results_dir) / "label_helper"
    label_path, truth_path = data_dir / "face_labels.csv", data_dir / "ground_truth.csv"
    labels = _existing(label_path, LABEL_COLUMNS, force)
    truth = _existing(truth_path, TRUTH_COLUMNS, force)
    notes = []
    for path in photos:
        image = read_image(path)
        faces = find_faces(image, engine, cfg).faces
        blank = [Match(i + 1, RED, None, 0.0, 0.0, "") for i in range(len(faces))]
        save_image(helper_dir / f"{path.stem}_faces.jpg", annotate.draw(image, faces, blank))
        if path.name not in set(labels["photo"]):
            rows = [[path.name, i + 1, round(f.center[0]), round(f.center[1]), ""]
                    for i, f in enumerate(faces)]
            labels = pd.concat([labels, pd.DataFrame(rows, columns=LABEL_COLUMNS)])
        if path.name not in set(truth["photo"]):
            rows = [[path.name, roll, ""] for roll in rolls]
            truth = pd.concat([truth, pd.DataFrame(rows, columns=TRUTH_COLUMNS)])
        notes.append(f"{path.name}: {len(faces)} faces")
    labels.to_csv(label_path, index=False)
    truth.to_csv(truth_path, index=False)
    notes += [f"Numbered photos: {helper_dir}", f"Fill roll_no in {label_path} "
              f"(use '{UNKNOWN_LABEL}' for strangers)", f"Fill present (0/1) in {truth_path}"]
    return notes


def _existing(path: Path, columns: list[str], force: bool) -> pd.DataFrame:
    if path.is_file() and not force:
        table = _read_csv(path, columns)
        return table[columns]
    return pd.DataFrame(columns=columns)
