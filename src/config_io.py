"""Load an unambiguous camera/pipeline configuration."""

import json
from pathlib import Path

from .contracts import Config


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(f"duplicate configuration key: {name!r}")
        fields[name] = value
    return fields


def read_config(path: Path) -> Config:
    with path.open(encoding="utf-8-sig") as config_file:
        config = json.load(config_file, object_pairs_hook=_unique_fields)
    if not isinstance(config, dict):
        raise ValueError(f"read_config: expected JSON object in {path}")
    return config
