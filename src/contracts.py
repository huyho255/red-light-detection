from dataclasses import dataclass
from typing import Any, Literal

Config = dict[str, Any]
Signal = Literal["red", "green", "yellow", "unknown"]
Verdict = Literal["candidate", "clear", "review"]


@dataclass(frozen=True)
class Frame:
    video_id: str
    index: int
    time_ms: int
    image: Any


@dataclass(frozen=True)
class Track:
    track_id: int
    category: str
    bbox: tuple[float, float, float, float]
    score: float


@dataclass(frozen=True)
class Crossing:
    event_id: str
    video_id: str
    index: int
    time_ms: int
    track: Track
    signal: Signal


@dataclass(frozen=True)
class Evidence:
    crossing: Crossing
    images: tuple[str, ...] = ()


@dataclass(frozen=True)
class Decision:
    event_id: str
    verdict: Verdict
    reason: str
    used_model: bool
