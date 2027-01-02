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
        self._lamp_rows: tuple[int, tuple[slice, slice, slice]] | None = None
        self.reset()

    def reset(self):
        self.dark = False
        self.conflict = False
        self.raw = "unknown"
        self.last_stable = "unknown"
        self.pwm_missing = 0

    def _lamp_slices(self, height: int) -> tuple[slice, slice, slice]:
        if self._lamp_rows is None or self._lamp_rows[0] != height:
            row = (np.arange(height) + 0.5) / height
            red_end = int(np.searchsorted(row, 0.34, side="left"))
            yellow_end = int(np.searchsorted(row, 0.66, side="right"))
            self._lamp_rows = (
                height, (slice(red_end), slice(red_end, yellow_end), slice(yellow_end, None))
            )
        return self._lamp_rows[1]

    def _color_hits(self, hue: np.ndarray, active: np.ndarray) -> list[str]:
        if self.vertical:
            red_rows, yellow_rows, green_rows = self._lamp_slices(hue.shape[0])
            red_hue, yellow_hue, green_hue = hue[red_rows], hue[yellow_rows], hue[green_rows]
            red_active, yellow_active, green_active = (
                active[red_rows], active[yellow_rows], active[green_rows]
            )
        else:
            red_hue = yellow_hue = green_hue = hue
            red_active = yellow_active = green_active = active
        yellow_min = 6 if self.vertical else 15
        counts = (
            ("red", np.count_nonzero(red_active & ((red_hue <= 10) | (red_hue >= 165)))),
            ("yellow", np.count_nonzero(yellow_active & (yellow_hue >= yellow_min) & (yellow_hue <= 36))),
            ("green", np.count_nonzero(green_active & (green_hue >= 40) & (green_hue <= 98))),
        )
        return [name for name, count in counts if count / active.size >= self.ratio]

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
        # Every accepted color pixel is bright, so no hit can reach min_ratio.
        if self.dark:
            return "unknown"
        active = (sat >= self.s) & bright
        hits = self._color_hits(hue, active)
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
