"""Geometry and track state for a fixed camera and one approach."""

from dataclasses import dataclass
from math import hypot, isfinite

Point = tuple[float, float]
SEGMENT_RELATIVE_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Sample:
    frame: int
    point: Point
    distance: float


class StopLine:
    def __init__(self, start: Point, end: Point, approach: Point, margin: float):
        if not all(map(isfinite, (*start, *end, *approach, margin))) or margin < 0:
            raise ValueError("expected finite points and a nonnegative margin")
        self.start = start
        self.dx, self.dy = end[0] - start[0], end[1] - start[1]
        self.length = hypot(self.dx, self.dy)
        self.margin = margin
        if self.length == 0:
            raise ValueError("stop_line needs two distinct points")

        side = self._signed_distance(approach)
        if abs(side) <= margin:
            raise ValueError("approach_point must be outside the stop-line margin")
        self.orientation = 1 if side > 0 else -1

    def _signed_distance(self, point: Point) -> float:
        x, y = point[0] - self.start[0], point[1] - self.start[1]
        return (self.dx * y - self.dy * x) / self.length

    def distance(self, point: Point) -> float:
        return self.orientation * self._signed_distance(point)

    def crossing_fraction(self, before: Sample, after: Sample) -> float | None:
        if before.distance == after.distance:
            return None
        fraction = before.distance / (before.distance - after.distance)
        if not 0 <= fraction <= 1:
            return None
        x = before.point[0] + fraction * (after.point[0] - before.point[0])
        y = before.point[1] + fraction * (after.point[1] - before.point[1])
        along = ((x - self.start[0]) * self.dx + (y - self.start[1]) * self.dy)
        length_squared = self.dx * self.dx + self.dy * self.dy
        # Interpolating a diagonal endpoint can round just outside the segment.
        tolerance = length_squared * SEGMENT_RELATIVE_TOLERANCE
        if -tolerance <= along <= length_squared + tolerance:
            return fraction
        return None


class CrossingTracker:
    def __init__(self, stop_line: StopLine, max_gap: int):
        self.stop_line = stop_line
        self.max_gap = max_gap
        self.approaches: dict[int, Sample] = {}
        self.latest_frames: dict[int, int] = {}

    def expire(self, frame: int) -> None:
        oldest = frame - self.max_gap
        self.approaches = {
            track: sample for track, sample in self.approaches.items()
            if sample.frame >= oldest
        }

        self.latest_frames = {
            track: latest for track, latest in self.latest_frames.items()
            if latest >= oldest
        }

    def observe(self, track: int, frame: int, point: Point) -> tuple[Sample, float] | None:
        latest = self.latest_frames.get(track)
        if latest is not None and frame <= latest:
            return None
        distance = self.stop_line.distance(point)
        self.latest_frames[track] = frame
        if distance > self.stop_line.margin:
            self.approaches[track] = Sample(frame, point, distance)
        elif distance < -self.stop_line.margin:
            before = self.approaches.pop(track, None)
            if before is not None and 0 < frame - before.frame <= self.max_gap:
                fraction = self.stop_line.crossing_fraction(
                    before, Sample(frame, point, distance)
                )
                if fraction is not None:
                    return before, fraction
        return None
