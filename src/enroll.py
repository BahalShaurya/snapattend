"""Enrol students from data/enroll/<roll_no>/ photos.

CLI: python -m src.enroll
Optional names: data/students.csv with columns roll_no,name
"""
from __future__ import annotations

import csv
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from . import db
from .config import Config, load_config
from .face_engine import FaceBackend, FaceEngine
from .gallery import Gallery
from .images import list_images, read_image

ROLL_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


@dataclass
class EnrolReport:
    roll_no: str
    stored: int = 0
    warnings: list[str] = field(default_factory=list)


def valid_roll(roll_no: str) -> bool:
    """Roll numbers double as folder names, so keep them simple."""
    return bool(ROLL_PATTERN.fullmatch(roll_no))


def enrol_student(
    conn: sqlite3.Connection,
    engine: FaceBackend,
    cfg: Config,
    roll_no: str,
    name: str,
    photos: Iterable[tuple[str, np.ndarray]],
) -> EnrolReport:
    """Store the largest face of each (label, image) pair as a locked embedding."""
    if not valid_roll(roll_no):
        raise ValueError(f"Invalid roll number {roll_no!r} (letters, digits, - and _ only)")
    report = EnrolReport(roll_no)
    gallery = Gallery(conn, cfg)
    for label, image in photos:
        faces = engine.detect(image)
        if not faces:
            report.warnings.append(f"{label}: no face found, skipped")
            continue
        if len(faces) > 1:
            report.warnings.append(f"{label}: {len(faces)} faces found, used the largest")
        db.upsert_student(conn, roll_no, name)
        largest = max(faces, key=lambda f: f.area)
        outcome = gallery.add_enrolment(roll_no, largest.embedding)
        if outcome.added:
            report.stored += 1
        else:
            report.warnings.append(f"{label}: {outcome.reason}, skipped")
    return report


def read_names(csv_path: Path) -> dict[str, str]:
    """roll_no -> name from students.csv, if the file exists."""
    if not csv_path.is_file():
        return {}
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        return {
            row["roll_no"].strip(): row["name"].strip()
            for row in csv.DictReader(handle)
            if row.get("roll_no") and row.get("name")
        }


def _load_photos(folder: Path, report_errors: list[str]) -> Iterable[tuple[str, np.ndarray]]:
    for path in list_images(folder):
        try:
            yield path.name, read_image(path)
        except ValueError as error:
            report_errors.append(f"{path.name}: {error}")


def enrol_folder(
    conn: sqlite3.Connection, engine: FaceBackend, cfg: Config
) -> list[EnrolReport]:
    """Enrol every sub-folder of data/enroll."""
    data_dir = cfg.path(cfg.data_dir)
    names = read_names(data_dir / "students.csv")
    known = db.student_names(conn)
    reports = []
    root = data_dir / "enroll"
    for folder in sorted(p for p in root.glob("*") if p.is_dir()):
        roll = folder.name
        if not valid_roll(roll):
            reports.append(EnrolReport(roll, warnings=["invalid folder name, skipped"]))
            continue
        errors: list[str] = []
        name = names.get(roll) or known.get(roll) or roll
        report = enrol_student(conn, engine, cfg, roll, name, _load_photos(folder, errors))
        report.warnings.extend(errors)
        if not list_images(folder):
            report.warnings.append("folder has no images")
        reports.append(report)
    return reports


def main() -> int:
    cfg = load_config()
    engine = FaceEngine(cfg)
    with db.open_db(cfg.path(cfg.db_path)) as conn:
        reports = enrol_folder(conn, engine, cfg)
        summary = Gallery(conn, cfg).summary()
    if not reports:
        print(f"No folders found in {cfg.path(cfg.data_dir) / 'enroll'}")
        return 1
    for report in reports:
        print(f"{report.roll_no}: stored {report.stored} new embedding(s)")
        for warning in report.warnings:
            print(f"  WARNING {warning}")
    print("\nGallery:")
    for row in summary:
        print(f"  {row['roll_no']:<14} {row['name']:<24} enrol={row['enrol']} "
              f"confirmed={row['confirmed']} auto={row['auto']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
