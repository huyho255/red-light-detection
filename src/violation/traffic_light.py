"""Read traffic signal in HSV with causal PWM LED flicker stabilization."""

import cv2
import numpy as np


def coords(values, size):
    if (
        not isinstance(values, (list, tuple))
        or len(values) != size
        or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in values)
    ):
        raise ValueError(f"expected {size} coordinates in [0,1]")
    return tuple(values)


def check_image(a):
    if (
        not isinstance(a, np.ndarray)
        or a.ndim != 3
        or a.shape[2] != 3
        or not a.size
        or a.dtype != np.uint8
    ):
        raise ValueError("expected nonempty H x W x 3 uint8 BGR")


class TrafficLight:
    def __init__(self, config):
        self.vertical = config.get("vertical_lamps", False)
        if type(self.vertical) is not bool:
            raise ValueError("vertical_lamps must be a boolean")
        self.roi = coords(config["light_roi"], 4)
        x, y, r, b = self.roi
        if x >= r or y >= b:
            raise ValueError("empty light_roi")
        self.s, self.v = config.get("min_s", 85), config.get("min_v", 130)
        self.ratio = config.get("min_ratio", 0.025)
        self.pwm_hold = config.get("pwm_hold", 0)
        if (
            any(type(u) is not int or not 0 < u <= 255 for u in (self.s, self.v))
            or type(self.ratio) not in (int, float)
            or not 0 < self.ratio <= 1
            or type(self.pwm_hold) is not int
            or self.pwm_hold < 0
        ):
            raise ValueError("invalid HSV thresholds")
        self.reset()

    def reset(self):
        self.dark = False
        self.conflict = False
        self.raw = "unknown"
        self.last_stable = "unknown"
        self.pwm_missing = 0

    def _read_raw(self, image):
        check_image(image)
        self.conflict = False
        self.dark = False
        h, w = image.shape[:2]
        x, y, r, b = [round(n * k) for n, k in zip(self.roi, (w, h, w, h))]
        if x >= r or y >= b:
            return "unknown"
        hue, sat, val = cv2.split(cv2.cvtColor(image[y:b, x:r], cv2.COLOR_BGR2HSV))
        bright = val >= self.v
        self.dark = np.count_nonzero(bright) / bright.size < self.ratio
        active = (sat >= self.s) & bright
        masks = {
            "red": (hue <= 10) | (hue >= 165),
            "yellow": (hue >= 15) & (hue <= 36),
            "green": (hue >= 40) & (hue <= 98),
        }
        # Với cụm đèn dọc, giới hạn màu theo vị trí từng bóng.
        if self.vertical:
            row = (np.arange(active.shape[0])[:, None] + 0.5) / active.shape[0]
            masks["red"] &= row < 0.34
            masks["yellow"] = (row >= 0.34) & (row <= 0.66) & (hue >= 6) & (hue <= 36)
            masks["green"] &= row > 0.66
        hits = [
            name
            for name, mask in masks.items()
            if np.count_nonzero(active & mask) / active.size >= self.ratio
        ]
        self.conflict = len(hits) > 1
        return hits[0] if len(hits) == 1 else "unknown"

    def read(self, image):
        raw = self.raw = self._read_raw(image)
        # Chỉ khung tối mới có thể là khoảng tắt do PWM.
        if raw == "unknown" and not self.dark:
            self.last_stable = "unknown"
            self.pwm_missing = 0
            return "unknown"
        if self.pwm_hold <= 0:
            return raw
        if raw in ("red", "green", "yellow"):
            self.last_stable = raw
            self.pwm_missing = 0
            return raw
        # Giữ pha đỏ/xanh qua tối đa pwm_hold khung tối do xung quét LED (không giữ pha vàng khi tắt).
        if self.last_stable in ("red", "green") and self.pwm_missing < self.pwm_hold:
            self.pwm_missing += 1
            return self.last_stable
        self.pwm_missing += 1
        return "unknown"

    @property
    def source(self):
        if self.conflict:
            return "mixed"
        if self.raw != "unknown":
            return "direct"
        if self.last_stable in ("red", "green") and 0 < self.pwm_missing <= self.pwm_hold:
            return "held"
        return "unknown"
