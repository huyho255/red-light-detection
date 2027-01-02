"""Load an unambiguous camera/pipeline configuration."""

import json
from pathlib import Path

from .contracts import Config


def _unique_fields(
    pairs: list[tuple[str, object]], standalone_camera: bool
) -> dict[str, object]:
    fields = {}
    for name, value in pairs:
        if name in fields:
            if standalone_camera:
                raise ValueError("duplicate camera configuration key")
            raise ValueError(f"duplicate configuration key: {name!r}")
        fields[name] = value
    return fields


def read_config(path: Path, *, standalone_camera: bool = False) -> Config:
    with path.open(encoding="utf-8-sig") as config_file:
        config = json.load(
            config_file, object_pairs_hook=lambda pairs: _unique_fields(pairs, standalone_camera)
        )
    if not isinstance(config, dict):
        if standalone_camera:
            raise ValueError("camera config must be a JSON object")
        raise ValueError(f"read_config: expected JSON object in {path}")
    return config
