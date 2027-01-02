"""Evaluate traffic crossing predictions against manually verified labels."""

import argparse
import csv
import json
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

from src.evaluation import EventKey, Label, Prediction, evaluate

KEY_FIELDS = ("video_id", "vehicle_id", "time_ms")
LABEL_FIELDS = (*KEY_FIELDS, "signal", "is_positive")
PREDICTION_FIELDS = (*KEY_FIELDS, "verdict")


def _rows(path: Path, required: tuple[str, ...]) -> Iterator[tuple[int, dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError(f"{path}: duplicate CSV header")
        missing = set(required) - set(fields)
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{reader.line_num}: malformed CSV row")
            yield reader.line_num, {name: row[name].strip() for name in required}


def _key(row: dict[str, str]) -> EventKey:
    return EventKey(row["video_id"], row["vehicle_id"], int(row["time_ms"]))


def read_labels(path: Path) -> list[Label]:
    labels = []
    for line, row in _rows(path, LABEL_FIELDS):
        try:
            if row["is_positive"] not in ("0", "1"):
                raise ValueError("is_positive must be 0 or 1")
            labels.append(Label(_key(row), row["signal"], row["is_positive"] == "1"))
        except ValueError as exc:
            raise ValueError(f"{path}:{line}: {exc}") from exc
    return labels


def read_predictions(path: Path) -> list[Prediction]:
    predictions = []
    for line, row in _rows(path, PREDICTION_FIELDS):
        try:
            predictions.append(Prediction(_key(row), row["verdict"]))
        except ValueError as exc:
            raise ValueError(f"{path}:{line}: {exc}") from exc
    return predictions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True, help="manual labels CSV")
    parser.add_argument("--predictions", type=Path, required=True, help="associated events CSV")
    parser.add_argument("--tolerance-ms", type=int, required=True, help="matching tolerance")
    args = parser.parse_args(argv)
    try:
        result = evaluate(
            read_labels(args.labels), read_predictions(args.predictions), args.tolerance_ms
        )
    except (OSError, csv.Error, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
