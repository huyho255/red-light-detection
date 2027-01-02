"""Finite line with hysteresis. A crossing must occur on the actual polyline."""

from dataclasses import dataclass
from math import hypot, ulp
from .traffic_light import coords


# Distances use normalized image coordinates, so subtraction can lose a unit-scale ULP.
NORMALIZED_ROUNDOFF = 4 * ulp(1.0)


@dataclass
class State:
    index: int
    x: float
    side: float
    armed: bool
    intersects: bool = False


class StopLine:
    def __init__(self, cfg):
        start, end = cfg["stop_line"]
        self.x0, self.y0 = coords(start, 2)
        self.x1, y1 = coords(end, 2)
        if self.x1 <= self.x0:
            raise ValueError("stop_line must run left to right")
        self.slope = (y1 - self.y0) / (self.x1 - self.x0)
        self.normal_length = hypot(1, self.slope)
        self.margin = cfg.get("margin", 0.01)
        if type(self.margin) not in (int, float) or not 0 <= self.margin < 1:
            raise ValueError("invalid margin")
        self.max_gap = cfg.get("max_gap", 5)
        if type(self.max_gap) is not int or self.max_gap < 0:
            raise ValueError("invalid max_gap")
        if cfg["direction"] not in ("up", "down"):
            raise ValueError("expected up or down")
        self.sign = 1 if cfg["direction"] == "up" else -1
        self.states = {}

    def expire(self, index):
        # Mất dấu quá max_gap khung thì bỏ trạng thái cũ.
        self.states = {k: v for k, v in self.states.items() if index - v.index - 1 <= self.max_gap}

    def update(self, key, index, x, y):
        side = (y - self.y0 - self.slope * (x - self.x0)) * self.sign / self.normal_length
        confirmation_margin = self.margin + NORMALIZED_ROUNDOFF
        state = self.states.get(key)
        if state is None:
            self.states[key] = State(index, x, side, side > confirmation_margin)
            return False
        if state.armed and state.side >= 0 > side:
            # Giao điểm phải nằm giữa hai đầu vạch.
            cross_x = state.x + (x - state.x) * state.side / (state.side - side)
            # An endpoint intersection is valid even if interpolation rounds outside the segment.
            state.intersects = (
                self.x0 - NORMALIZED_ROUNDOFF <= cross_x <= self.x1 + NORMALIZED_ROUNDOFF
            )
        state.index, state.x, state.side = index, x, side
        if side > confirmation_margin:
            state.armed, state.intersects = True, False
        elif side < -confirmation_margin:
            emit = state.armed and state.intersects
            state.armed, state.intersects = False, False
            return emit
        return False
