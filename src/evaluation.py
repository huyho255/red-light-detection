"""Evaluate manually associated traffic crossings without model dependencies."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

SIGNALS = frozenset({"red", "green", "yellow", "unknown"})
VERDICTS = frozenset({"candidate", "clear", "review"})
TimedIndex = tuple[int, int]
Score = tuple[int, int]
Group = tuple[str, str]
MATCH = 0
SKIP_LABEL = 1
SKIP_PREDICTION = 2


@dataclass(frozen=True)
class EventKey:
    video_id: str
    vehicle_id: str
    time_ms: int

    def __post_init__(self) -> None:
        if not all(
            isinstance(value, str) and value.strip()
            for value in (self.video_id, self.vehicle_id)
        ):
            raise ValueError("video_id and vehicle_id must be nonempty strings")
        if type(self.time_ms) is not int or self.time_ms < 0:
            raise ValueError("time_ms must be a nonnegative integer")


@dataclass(frozen=True)
class Label:
    key: EventKey
    signal: str
    is_positive: bool

    def __post_init__(self) -> None:
        if not isinstance(self.signal, str) or self.signal not in SIGNALS:
            raise ValueError(f"unsupported ground-truth signal: {self.signal!r}")
        if type(self.is_positive) is not bool:
            raise ValueError("is_positive must be boolean")
        if self.is_positive and self.signal != "red":
            raise ValueError("positive ground-truth events must have a red signal")


@dataclass(frozen=True)
class Prediction:
    key: EventKey
    verdict: str

    def __post_init__(self) -> None:
        if not isinstance(self.verdict, str) or self.verdict not in VERDICTS:
            raise ValueError(f"unsupported prediction verdict: {self.verdict!r}")


@dataclass(frozen=True)
class Match:
    label_index: int
    prediction_index: int
    error_ms: int


@dataclass(frozen=True)
class Evaluation:
    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None
    label_count: int
    matched_count: int
    prediction_count: int
    review_count: int
    review_rate: float | None
    timestamp_mae_ms: float | None
    matches: tuple[Match, ...]
    unmatched_labels: tuple[int, ...]
    unmatched_predictions: tuple[int, ...]


def _group_times(
    rows: Sequence[Label | Prediction],
) -> dict[Group, list[TimedIndex]]:
    groups: dict[Group, list[TimedIndex]] = defaultdict(list)
    for index, row in enumerate(rows):
        key = row.key
        groups[(key.video_id, key.vehicle_id)].append((key.time_ms, index))
    for entries in groups.values():
        entries.sort()
    return groups


def _decision_table(
    labels: list[TimedIndex], predictions: list[TimedIndex], tolerance_ms: int
) -> list[bytearray]:
    """Keep two score rows and byte-sized traceback choices."""
    steps = [bytearray(len(predictions)) for _ in labels]
    following: list[Score] = [(0, 0)] * (len(predictions) + 1)
    # Uncrossing feasible pairs cannot increase absolute error, so ordered DP
    # maximizes match count before minimizing the total time error.
    for label_pos in range(len(labels) - 1, -1, -1):
        current: list[Score] = [(0, 0)] * (len(predictions) + 1)
        for pred_pos in range(len(predictions) - 1, -1, -1):
            best, action = following[pred_pos], SKIP_LABEL
            if current[pred_pos + 1] > best:
                best, action = current[pred_pos + 1], SKIP_PREDICTION
            error = abs(labels[label_pos][0] - predictions[pred_pos][0])
            if error <= tolerance_ms:
                count, neg_error = following[pred_pos + 1]
                matched = (count + 1, neg_error - error)
                if matched >= best:
                    best, action = matched, MATCH
            current[pred_pos] = best
            steps[label_pos][pred_pos] = action
        following = current
    return steps


def _complete_group_matches(
    labels: list[TimedIndex], predictions: list[TimedIndex], tolerance_ms: int
) -> list[Match] | None:
    if len(labels) != len(predictions):
        return None
    matches = []
    for (label_time, label_index), (pred_time, pred_index) in zip(labels, predictions):
        error = abs(label_time - pred_time)
        if error > tolerance_ms:
            return None
        matches.append(Match(label_index, pred_index, error))
    # A complete order-preserving pairing already achieves both objectives.
    return matches


def _match_group(
    labels: list[TimedIndex], predictions: list[TimedIndex], tolerance_ms: int
) -> list[Match]:
    if not labels or not predictions:
        return []
    if (
        labels[-1][0] + tolerance_ms < predictions[0][0]
        or predictions[-1][0] + tolerance_ms < labels[0][0]
    ):
        return []
    complete = _complete_group_matches(labels, predictions, tolerance_ms)
    if complete is not None:
        return complete
    return _match_ambiguous_group(labels, predictions, tolerance_ms)


def _match_ambiguous_group(
    labels: list[TimedIndex], predictions: list[TimedIndex], tolerance_ms: int
) -> list[Match]:
    steps = _decision_table(labels, predictions, tolerance_ms)
    label_pos = pred_pos = 0
    matches = []
    while label_pos < len(labels) and pred_pos < len(predictions):
        action = steps[label_pos][pred_pos]
        if action == MATCH:
            label_time, label_index = labels[label_pos]
            pred_time, pred_index = predictions[pred_pos]
            matches.append(Match(label_index, pred_index, abs(label_time - pred_time)))
            label_pos += 1
            pred_pos += 1
        elif action == SKIP_LABEL:
            label_pos += 1
        else:
            pred_pos += 1
    return matches


def match_crossings(
    labels: Sequence[Label], predictions: Sequence[Prediction], tolerance_ms: int
) -> tuple[Match, ...]:
    if type(tolerance_ms) is not int or tolerance_ms < 0:
        raise ValueError("tolerance_ms must be a nonnegative integer")
    if len({label.key for label in labels}) != len(labels):
        raise ValueError("duplicate ground-truth event")
    label_groups = _group_times(labels)
    pred_groups = _group_times(predictions)
    matches = [
        match
        for group, label_times in label_groups.items()
        for match in _match_group(label_times, pred_groups.get(group, []), tolerance_ms)
    ]
    return tuple(sorted(matches, key=lambda match: match.label_index))


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def evaluate(
    labels: Sequence[Label], predictions: Sequence[Prediction], tolerance_ms: int
) -> Evaluation:
    matches = match_crossings(labels, predictions, tolerance_ms)
    tp = sum(
        labels[match.label_index].is_positive
        and predictions[match.prediction_index].verdict == "candidate"
        for match in matches
    )
    positive_predictions = sum(row.verdict == "candidate" for row in predictions)
    positive_labels = sum(row.is_positive for row in labels)
    fp, fn = positive_predictions - tp, positive_labels - tp
    reviews = sum(row.verdict == "review" for row in predictions)
    matched_labels = {match.label_index for match in matches}
    matched_predictions = {match.prediction_index for match in matches}
    return Evaluation(
        tp=tp, fp=fp, fn=fn,
        precision=_ratio(tp, tp + fp), recall=_ratio(tp, tp + fn),
        f1=_ratio(2 * tp, 2 * tp + fp + fn),
        label_count=len(labels), matched_count=len(matches),
        prediction_count=len(predictions), review_count=reviews,
        review_rate=_ratio(reviews, len(predictions)),
        timestamp_mae_ms=_ratio(sum(match.error_ms for match in matches), len(matches)),
        matches=matches,
        unmatched_labels=tuple(
            index for index in range(len(labels)) if index not in matched_labels
        ),
        unmatched_predictions=tuple(
            index for index in range(len(predictions)) if index not in matched_predictions
        ),
    )
