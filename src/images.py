"""Image loading and saving that also works with non-ASCII Windows paths."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def decode_image(data: bytes) -> np.ndarray:
    """Decode file bytes into a BGR image (EXIF rotation is applied)."""
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR) if buffer.size else None
    if image is None:
        raise ValueError("Not a readable image (use JPG or PNG; HEIC is not supported)")
    return image


def read_image(path: Path | str) -> np.ndarray:
    """Read an image file as BGR."""
    return decode_image(Path(path).read_bytes())


def save_image(path: Path | str, image: np.ndarray) -> Path:
    """Write an image, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        raise ValueError(f"Could not encode {path.name}")
    path.write_bytes(encoded.tobytes())
    return path


def list_images(folder: Path | str) -> list[Path]:
    """Image files directly inside a folder, sorted by name."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
