"""Identify selfies by best cosine similarity.

CLI: python -m src.identify path/to/selfie.jpg
     python -m src.identify data/selfies      (files named <roll_no>*.jpg are scored)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import db
from .config import Config, load_config
from .face_engine import FaceBackend, FaceEngine
from .gallery import Gallery
from .images import list_images, read_image
from .matcher import similarity_matrix


def rank_students(
    image: np.ndarray,
    engine: FaceBackend,
    gallery: dict[str, np.ndarray],
    cfg: Config,
) -> list[tuple[str, float]]:
    """Students sorted by similarity to the largest face; empty if no face."""
    faces = engine.detect(image)
    if not faces or not gallery:
        return []
    face = max(faces, key=lambda f: f.area)
    rolls = sorted(gallery)
    scores = similarity_matrix(face.embedding[None, :], gallery, rolls, cfg.gallery_agg)[0]
    return sorted(zip(rolls, scores.tolist()), key=lambda item: item[1], reverse=True)


def expected_roll(filename: str, rolls: list[str]) -> str | None:
    """Roll number encoded in a file name such as <roll_no>_selfie.jpg."""
    stem = Path(filename).stem
    hits = [r for r in rolls if stem == r or stem.startswith((f"{r}_", f"{r}-", f"{r} "))]
    return max(hits, key=len) if hits else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Identify selfies")
    parser.add_argument("path", help="one image, or a folder of images")
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args(argv)

    cfg = load_config()
    target = Path(args.path)
    photos = list_images(target) if target.is_dir() else [target]
    engine = FaceEngine(cfg)
    with db.open_db(cfg.path(cfg.db_path)) as conn:
        names = db.student_names(conn)
        gallery = Gallery(conn, cfg).load()
    if not gallery:
        print("No students enrolled. Run: python -m src.enroll")
        return 1
    correct = scored = 0
    for path in photos:
        ranking = rank_students(read_image(path), engine, gallery, cfg)
        expected = expected_roll(path.name, list(names))
        if not ranking:
            print(f"{path.name}: no face found")
            scored += expected is not None
            continue
        best, score = ranking[0]
        verdict = "unknown (below T_LOW)" if score < cfg.T_LOW else f"{best} {names[best]}"
        line = f"{path.name}: {verdict}  similarity={score:.3f}"
        if expected:
            scored += 1
            ok = best == expected and score >= cfg.T_LOW
            correct += ok
            line += f"  [{'CORRECT' if ok else 'WRONG, expected ' + expected}]"
        print(line)
        for roll, value in ranking[: args.top]:
            print(f"    {roll:<14} {value:6.3f}")
    if scored:
        print(f"\nCorrect: {correct}/{scored}")
        untested = set(names) - {expected_roll(p.name, list(names)) for p in photos}
        if untested:
            print("No selfie for: " + ", ".join(sorted(untested)))
    return 0 if correct == scored else 2


if __name__ == "__main__":
    sys.exit(main())
