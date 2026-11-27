"""Group photo pipeline: detect, check quality, match, annotate.

CLI: python -m src.pipeline data/test_photos --compare-tiling
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import annotate, db
from .config import Config, load_config
from .face_engine import Face, FaceBackend, FaceEngine
from .gallery import Gallery
from .images import list_images, read_image, save_image
from .matcher import AMBER, GREEN, RED, Match, absent_candidates, match_faces, similarity_matrix
from .quality import Quality, assess
from .tiling import detect_tiled


@dataclass(frozen=True)
class Detection:
    """Faces found in one photo (reusable across matching settings)."""

    faces: list[Face]
    qualities: list[Quality]
    seconds: float


@dataclass(frozen=True)
class PhotoResult:
    detection: Detection
    rolls: list[str]
    matches: list[Match]
    absent: list[str]
    annotated: np.ndarray
    seconds: float

    def count(self, status: str) -> int:
        return sum(m.status == status for m in self.matches)


def reading_order(faces: list[Face]) -> list[Face]:
    """Number faces row by row (top to bottom), left to right."""
    if not faces:
        return []
    band = float(np.median([f.bbox[3] - f.bbox[1] for f in faces])) or 1.0
    return sorted(faces, key=lambda f: (int(f.center[1] // band), f.center[0]))


def find_faces(
    image: np.ndarray, engine: FaceBackend, cfg: Config, use_tiling: bool = True
) -> Detection:
    """Detect, number, embed and quality-check every face."""
    start = time.perf_counter()
    faces = detect_tiled(image, engine.locate, cfg) if use_tiling else engine.locate(image)
    faces = engine.embed(image, reading_order(faces))
    qualities = [assess(image, face, cfg) for face in faces]
    return Detection(faces, qualities, time.perf_counter() - start)


def match_detection(
    detection: Detection,
    gallery: dict[str, np.ndarray],
    rolls: list[str],
    cfg: Config,
    one_to_one: bool = True,
) -> tuple[list[Match], np.ndarray]:
    """Match detected faces against a gallery; also return the score matrix."""
    vectors = (
        np.stack([f.embedding for f in detection.faces])
        if detection.faces else np.empty((0, db.EMBEDDING_DIM), dtype=np.float32)
    )
    scores = similarity_matrix(vectors, gallery, rolls, cfg.gallery_agg)
    ok = [q.ok for q in detection.qualities]
    return match_faces(scores, rolls, ok, cfg, one_to_one), scores


def analyse(
    image: np.ndarray,
    engine: FaceBackend,
    gallery: dict[str, np.ndarray],
    rolls: list[str],
    cfg: Config,
    use_tiling: bool = True,
    one_to_one: bool = True,
) -> PhotoResult:
    """Run the whole pipeline on one photo."""
    start = time.perf_counter()
    detection = find_faces(image, engine, cfg, use_tiling)
    matches, _ = match_detection(detection, gallery, rolls, cfg, one_to_one)
    annotated = annotate.draw(image, detection.faces, matches)
    return PhotoResult(
        detection, rolls, matches, absent_candidates(rolls, matches),
        annotated, time.perf_counter() - start,
    )


def _expand(paths: list[str]) -> list[Path]:
    """Accept files or folders (Windows does not expand wildcards)."""
    found: list[Path] = []
    for item in map(Path, paths):
        found.extend(list_images(item) if item.is_dir() else [item])
    return found


def _report(path: Path, result: PhotoResult, names: dict[str, str]) -> None:
    print(f"\n{path.name}: {len(result.matches)} faces in {result.seconds:.1f} s")
    print(f"  green={result.count(GREEN)} amber={result.count(AMBER)} "
          f"red={result.count(RED)} absent={len(result.absent)}")
    for match, quality in zip(result.matches, result.detection.qualities):
        who = f"{match.roll_no} {names[match.roll_no]}" if match.roll_no else "unknown"
        note = f" [{', '.join(quality.reasons)}]" if quality.reasons else ""
        print(f"  #{match.face_no:<3} {match.status:<5} {match.similarity:6.3f}  "
              f"{who}  ({match.reason}){note}")
    if result.absent:
        print("  absent candidates: " + ", ".join(result.absent))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run attendance matching on class photos")
    parser.add_argument("photos", nargs="+", help="image files or folders")
    parser.add_argument("--compare-tiling", action="store_true",
                        help="also count faces without tiling")
    parser.add_argument("--no-tiling", action="store_true")
    parser.add_argument("--show", action="store_true", help="open each annotated image")
    args = parser.parse_args(argv)

    cfg = load_config()
    photos = _expand(args.photos)
    if not photos:
        print("No images found.")
        return 1
    engine = FaceEngine(cfg)
    with db.open_db(cfg.path(cfg.db_path)) as conn:
        names = db.student_names(conn)
        gallery = Gallery(conn, cfg).load()
    if not names:
        print("Warning: no students enrolled; every face will be unknown.")
    for path in photos:
        image = read_image(path)
        result = analyse(image, engine, gallery, list(names), cfg, not args.no_tiling)
        _report(path, result, names)
        if args.compare_tiling:
            tiled = len(find_faces(image, engine, cfg, True).faces)
            plain = len(find_faces(image, engine, cfg, False).faces)
            print(f"  faces found: with tiling={tiled}, without tiling={plain}")
        output = cfg.path(cfg.results_dir) / "annotated" / f"{path.stem}_annotated.jpg"
        save_image(output, result.annotated)
        print(f"  annotated image: {output}")
        if args.show:
            import cv2

            cv2.namedWindow(path.name, cv2.WINDOW_NORMAL)
            cv2.imshow(path.name, result.annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
