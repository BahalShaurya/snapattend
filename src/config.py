"""Load and validate config.yaml."""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"


@dataclass(frozen=True)
class Config:
    """Typed view of config.yaml (attribute names equal the YAML keys)."""

    T_HIGH: float
    T_LOW: float
    MARGIN: float
    gallery_agg: str
    rolling_slots: int
    dup_sim: float
    evict_policy: str
    auto_update: bool
    auto_update_extra_margin: float
    det_size: int
    det_sizes_extra: list[int]
    det_thresh: float
    tile_size: int
    tile_overlap: float
    nms_iou: float
    tile_edge_px: int
    min_face_px: int
    blur_min_var: float
    max_yaw: float
    max_roll_deg: float
    pitch_min: float
    pitch_max: float
    keep_uploaded_photos: bool
    use_gpu: bool
    db_path: str
    data_dir: str
    model_dir: str
    results_dir: str
    model_url: str
    model_sha256: str
    eval_sweep_step: float
    eval_target_far: float
    eval_low_recall: float
    root: Path = PROJECT_ROOT

    def path(self, value: str) -> Path:
        """Resolve a configured path against the folder holding the config."""
        candidate = Path(value)
        return candidate if candidate.is_absolute() else self.root / candidate

    def with_values(self, **changes: Any) -> "Config":
        """Return a validated copy with some values replaced."""
        updated = replace(self, **changes)
        validate(updated)
        return updated


def validate(cfg: Config) -> None:
    """Raise ValueError for settings that would give meaningless results."""
    checks = [
        (cfg.T_LOW <= cfg.T_HIGH, "T_LOW must not exceed T_HIGH"),
        (cfg.MARGIN >= 0, "MARGIN must be >= 0"),
        (cfg.gallery_agg in ("max", "top3_mean"), "gallery_agg must be max or top3_mean"),
        (cfg.evict_policy in ("redundant", "oldest"), "evict_policy must be redundant or oldest"),
        (cfg.rolling_slots >= 0, "rolling_slots must be >= 0"),
        (cfg.tile_size > 0, "tile_size must be positive"),
        (0 <= cfg.tile_overlap < 1, "tile_overlap must be in [0, 1)"),
        (cfg.det_size > 0 and cfg.det_size % 32 == 0, "det_size must be a multiple of 32"),
        (all(s > 0 and s % 32 == 0 for s in cfg.det_sizes_extra),
         "det_sizes_extra values must be multiples of 32"),
        (0 < cfg.eval_sweep_step <= 0.5, "eval_sweep_step must be in (0, 0.5]"),
    ]
    for passed, message in checks:
        if not passed:
            raise ValueError(f"Invalid config: {message}")


def load_config(path: Path | str = DEFAULT_CONFIG) -> Config:
    """Read a YAML file into a Config, rejecting missing or unknown keys."""
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    expected = {f.name for f in fields(Config)} - {"root"}
    missing, unknown = expected - raw.keys(), raw.keys() - expected
    if missing or unknown:
        raise ValueError(
            f"Invalid config {path.name}: missing={sorted(missing)} unknown={sorted(unknown)}"
        )
    cfg = Config(**raw, root=path.parent)
    validate(cfg)
    return cfg
