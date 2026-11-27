"""One-time setup step (needs internet): fetch buffalo_l and verify it.

CLI: python -m src.download_models
     python -m src.download_models --zip path/to/buffalo_l.zip   (offline copy)
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from .config import load_config
from .face_engine import MODEL_FILES

CHUNK = 1 << 20


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, target: Path) -> None:
    """Stream a file to disk with a simple progress line."""
    with urllib.request.urlopen(url, timeout=60) as response, target.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while block := response.read(CHUNK):
            out.write(block)
            done += len(block)
            if total:
                print(f"\r  {done / total:6.1%} of {total / 1e6:.0f} MB", end="", flush=True)
    print()


def install(zip_path: Path, expected_sha: str, model_dir: Path) -> None:
    """Verify the archive and extract only the two models the app uses."""
    actual = sha256_of(zip_path)
    if actual != expected_sha:
        raise ValueError(f"Checksum mismatch (got {actual}); download again")
    model_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for name in MODEL_FILES:
            member = next(m for m in archive.namelist() if Path(m).name == name)
            (model_dir / name).write_bytes(archive.read(member))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install the face models")
    parser.add_argument("--zip", type=Path, help="use an already downloaded buffalo_l.zip")
    args = parser.parse_args(argv)
    cfg = load_config()
    model_dir = cfg.path(cfg.model_dir)
    if all((model_dir / name).is_file() for name in MODEL_FILES):
        print(f"Models already installed in {model_dir}")
        return 0
    try:
        if args.zip:
            install(args.zip, cfg.model_sha256, model_dir)
        else:
            with tempfile.TemporaryDirectory() as temp:
                archive = Path(temp) / "buffalo_l.zip"
                print(f"Downloading {cfg.model_url}")
                download(cfg.model_url, archive)
                install(archive, cfg.model_sha256, model_dir)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        print(f"Model setup failed: {error}")
        return 1
    print(f"Models installed in {model_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
