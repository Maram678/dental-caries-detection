"""Settings for the web app and the detector, read from a YAML file."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


@dataclass(frozen=True)
class Settings:
    """All paths and thresholds in one place. Defaults mirror configs/default.yaml."""

    weights: Path = Path("weights/best.pt")
    yolov5_source: str = "ultralytics/yolov5:master"
    device: str = ""
    image_size: int = 416
    conf_threshold: float = 0.1
    iou_threshold: float = 0.45
    classes: tuple[int, ...] | None = (0,)
    max_detections: int = 1000
    overlay_color: tuple[int, int, int] = (255, 0, 0)
    overlay_alpha: float = 0.2
    allowed_extensions: tuple[str, ...] = ("jpg", "jpeg", "png", "bmp", "webp")
    max_upload_mb: float = 10
    save_dir: Path | None = None


def load_settings(path: str | Path | None = None) -> Settings:
    """Build Settings from a YAML file, then apply environment overrides.

    The file is `path`, else $CARIES_CONFIG, else configs/default.yaml when it exists.
    A path given explicitly (argument or environment) must exist.
    """
    explicit = path or os.environ.get("CARIES_CONFIG")
    config_path = Path(explicit) if explicit else DEFAULT_CONFIG_PATH
    values: dict = {}
    if config_path.is_file():
        values = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    elif explicit:
        raise FileNotFoundError(f"Config file not found: {config_path}")

    known = {f.name for f in fields(Settings)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"Unknown setting(s) in {config_path}: {', '.join(unknown)}")

    if os.environ.get("CARIES_WEIGHTS"):
        values["weights"] = os.environ["CARIES_WEIGHTS"]
    if os.environ.get("YOLOV5_SOURCE"):
        values["yolov5_source"] = os.environ["YOLOV5_SOURCE"]

    return Settings(**_normalise(values))


def _normalise(values: dict) -> dict:
    """Convert YAML scalars and lists to the types Settings declares."""
    out = dict(values)
    if "weights" in out:
        out["weights"] = Path(out["weights"])
    if "save_dir" in out:
        out["save_dir"] = Path(out["save_dir"]) if out["save_dir"] else None
    if "device" in out:
        out["device"] = "" if out["device"] is None else str(out["device"])
    if "classes" in out:
        out["classes"] = None if out["classes"] is None else tuple(int(c) for c in out["classes"])
    if "overlay_color" in out:
        out["overlay_color"] = tuple(int(c) for c in out["overlay_color"])
    if "allowed_extensions" in out:
        out["allowed_extensions"] = tuple(
            str(e).lower().lstrip(".") for e in out["allowed_extensions"]
        )
    return out
