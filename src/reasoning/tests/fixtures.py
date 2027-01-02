import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from src.contracts import Config, Crossing, Signal, Track

REPO_ROOT = Path(__file__).resolve().parents[3]
LOCAL_DIR = REPO_ROOT / "src" / "reasoning" / ".local"
CONFIG_PATH = REPO_ROOT / "configs" / "config.json"

SAMPLE_TRACK = Track(7, "car", (40, 25, 60, 40), 0.9)


def load_config(use_gemma: bool) -> Config:
    config: Config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["use_gemma"] = use_gemma
    return config


def make_crossing(
    signal: Signal = "red", track_id: int = 7, index: int = 3
) -> Crossing:
    track = Track(
        track_id,
        SAMPLE_TRACK.category,
        SAMPLE_TRACK.bbox,
        SAMPLE_TRACK.score,
    )
    event_id = f"demo:{track_id}:{index}"
    return Crossing(event_id, "demo", index, 120, track, signal)


def make_image_dir() -> Path:
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="test_images_", dir=LOCAL_DIR))


def write_image(
    directory: Path, name: str, size: tuple[int, int] = (100, 100)
) -> str:
    width, height = size
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    left, top, right, bottom = (int(coord) for coord in SAMPLE_TRACK.bbox)
    cv2.rectangle(canvas, (left, top), (right, bottom), (0, 255, 0), 1)
    image_path = directory / name
    ok = cv2.imwrite(str(image_path), canvas)
    if not ok:
        raise RuntimeError(f"write_image: failed to write {image_path}")
    return str(image_path)


def write_corrupt_image(directory: Path, name: str) -> str:
    image_path = directory / name
    image_path.write_bytes(b"not-a-valid-png-image")
    return str(image_path)


def json_reply(context: str, reason: str = "scene checked") -> str:
    return json.dumps({"context": context, "reason": reason})
