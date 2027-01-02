import math
from numbers import Real

from src.contracts import Crossing, Frame, Track
from .line_crossing import StopLine
from .motion import sample, contraction
from .traffic_light import TrafficLight, check_image


class Monitor:
    def __init__(self, config):
        if not isinstance(config, dict):
            raise TypeError("expected config dictionary")
        cfg = config.get("violation", config)
        if not isinstance(cfg, dict):
            raise ValueError("violation must be a configuration object")
        cuts = cfg.get("scene_breaks", [])
        if not isinstance(cuts, list) or any(type(i) is not int or i < 0 for i in cuts):
            raise ValueError("invalid scene_breaks")
        self.scene_breaks = set(cuts)
        self.line = StopLine(cfg)
        self.light = TrafficLight(cfg)
        motion_guard = cfg.get("motion_guard", False)
        if type(motion_guard) is not bool:
            raise ValueError("motion_guard must be a boolean")
        self.guard = motion_guard and self.line.sign == 1
        self.emitted: set[int] = set()
        self.samples = {}
        self.video = None
        self.signal = "unknown"

    def observe(self, frame: Frame, tracks: list[Track]) -> list[Crossing]:
        if not isinstance(frame, Frame) or not isinstance(frame.video_id, str) or not frame.video_id:
            raise ValueError("invalid Frame")
        check_image(frame.image)
        if any(type(n) is not int or n < 0 for n in (frame.index, frame.time_ms)):
            raise ValueError("invalid frame numbers")
        if self.video == frame.video_id and (frame.index <= self.index or frame.time_ms < self.time):
            raise ValueError("non-monotonic frames")
        h, w = frame.image.shape[:2]
        unique = {}
        for t in tracks:
            if not isinstance(t, Track) or type(t.track_id) is not int or t.track_id < 0:
                raise ValueError("invalid track")
            if t.track_id in unique:
                raise ValueError("duplicate ID")
            l, top, r, b = t.bbox
            if (
                not all(
                    isinstance(z, Real) and not isinstance(z, bool) and math.isfinite(z)
                    for z in (*t.bbox, t.score)
                )
                or not (0 <= l < r <= w and 0 <= top < b <= h and 0 <= t.score <= 1)
                or t.category not in ("car", "motorcycle", "truck", "bus")
            ):
                raise ValueError("invalid track geometry, category or score")
            unique[t.track_id] = (t, (float(l) + float(r)) / (2 * w), float(b) / h)
        new_scene = self.video != frame.video_id or any(
            self.index < cut <= frame.index for cut in self.scene_breaks
        )
        if new_scene:
            self.line.states.clear()
            self.samples.clear()
            self.emitted.clear()
        if new_scene or frame.index != self.index + 1:
            self.light.reset()
        self.video, self.index, self.time = frame.video_id, frame.index, frame.time_ms
        self.signal = self.light.read(frame.image)
        self.line.expire(frame.index)
        self.samples = {
            key: previous for key, previous in self.samples.items()
            if key in self.line.states and self.line.states[key].index == frame.index - 1
        }
        events = []
        for key, (track, x, y) in unique.items():
            if key in self.emitted:
                continue
            crossed = self.line.update(key, frame.index, x, y)
            state = self.line.states[key]
            old = self.samples.pop(key, None)
            if crossed and self.guard and old is not None and contraction(old, frame.image, track.bbox):
                crossed = False
            if self.guard and state.armed and abs(state.side) < 0.12:
                self.samples[key] = sample(frame.image, track.bbox)
            if crossed:
                self.emitted.add(key)
                events.append(
                    Crossing(
                        f"{self.video}:{key}:{self.index}",
                        self.video,
                        self.index,
                        self.time,
                        track,
                        self.signal,
                    )
                )
        return events
