"""Load an unambiguous configuration and validate JSON object keys."""

import json
from pathlib import Path

from .contracts import Config


def unique_json_fields(
    pairs: list[tuple[str, object]], duplicate_error: str
) -> dict[str, object]:
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(duplicate_error.format(name=name))
        fields[name] = value
    return fields


def read_config(path: Path, *, standalone_camera: bool = False) -> Config:
    duplicate_error = (
        "duplicate camera configuration key" if standalone_camera
        else "duplicate configuration key: {name!r}"
    )
    with path.open(encoding="utf-8-sig") as config_file:
        config = json.load(
            config_file, object_pairs_hook=lambda pairs: unique_json_fields(pairs, duplicate_error)
        )
    if not isinstance(config, dict):
        if standalone_camera:
            raise ValueError("camera config must be a JSON object")
        raise ValueError(f"read_config: expected JSON object in {path}")
    return config
