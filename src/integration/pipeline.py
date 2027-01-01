from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from src.contracts import Config, Crossing, Decision, Evidence, Frame


@dataclass
class Modules:
    detector: Any
    monitor: Any
    reviewer: Any


def load_modules(config: Config) -> Modules:
    from src.detection import Detector
    from src.reasoning import Reviewer
    from src.violation import Monitor

    return Modules(Detector(config), Monitor(config), Reviewer(config))


def analyze_frames(frames: Iterable[Frame], modules: Modules) -> list[Decision]:
    decisions = []
    for frame in frames:
        tracks = modules.detector.detect(frame)
        for crossing in modules.monitor.observe(frame, tracks):
            decisions.append(review_crossing(crossing, modules))
    return decisions


def review_crossing(
    crossing: Crossing,
    modules: Modules,
    image_paths: tuple[str, ...] = (),
) -> Decision:
    decision = modules.reviewer.evaluate(Evidence(crossing, image_paths))
    if decision.event_id != crossing.event_id:
        raise ValueError(f"review_crossing: unexpected id {decision.event_id!r}")
    return decision
