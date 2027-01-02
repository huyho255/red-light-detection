from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from src.contracts import Config, Crossing, Decision, Evidence, Frame, Track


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
        seen: set[str] = set()
        for crossing in modules.monitor.observe(frame, tracks):
            validate_crossing_frame(crossing, frame, tracks)
            if crossing.event_id in seen:
                raise ValueError(f"duplicate crossing: {crossing.event_id}")
            seen.add(crossing.event_id)
            decisions.append(review_crossing(crossing, modules))
    return decisions


def validate_crossing_frame(
    crossing: Crossing, frame: Frame, tracks: list[Track]
) -> None:
    if (crossing.video_id, crossing.index, crossing.time_ms) != (
        frame.video_id, frame.index, frame.time_ms
    ):
        raise ValueError("crossing does not match the current frame")
    expected_id = f"{frame.video_id}:{crossing.track.track_id}:{frame.index}"
    if crossing.event_id != expected_id:
        raise ValueError(f"invalid crossing event_id: {crossing.event_id!r}")
    if crossing.track not in tracks:
        raise ValueError("crossing track does not match a current detection")


def review_crossing(
    crossing: Crossing,
    modules: Modules,
    image_paths: tuple[str, ...] = (),
) -> Decision:
    decision = modules.reviewer.evaluate(Evidence(crossing, image_paths))
    if decision.event_id != crossing.event_id:
        raise ValueError(f"review_crossing: unexpected id {decision.event_id!r}")
    if decision.verdict not in ("candidate", "clear", "review"):
        raise ValueError(f"unexpected verdict: {decision.verdict!r}")
    return decision
