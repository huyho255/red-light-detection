"""T06 v1, as specified by the three module briefs. Pixel boxes are xyxy."""

from dataclasses import dataclass
from typing import Literal
from numpy import ndarray


@dataclass(frozen=True)
class Frame:
    video_id: str
    index: int
    time_ms: int
    image: ndarray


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
    signal: Literal["red", "green", "yellow", "unknown"]


@dataclass(frozen=True)
class Evidence:
    crossing: Crossing
    images: tuple[str, ...] = ()


@dataclass(frozen=True)
class Decision:
    event_id: str
    verdict: Literal["candidate", "clear", "review"]
    reason: str
    used_model: bool
