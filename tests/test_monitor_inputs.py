import unittest

import numpy as np

from src.contracts import Frame, Track
from src.violation.monitor import Monitor


class MonitorInputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.monitor = Monitor({
            "stop_line": [[0, 0.5], [1, 0.5]],
            "direction": "up",
            "light_roi": [0, 0, 1, 1],
        })
        self.frame = Frame("demo", 0, 0, np.zeros((10, 10, 3), dtype=np.uint8))

    def test_boolean_score_is_not_a_probability(self) -> None:
        with self.assertRaises(ValueError):
            self.monitor.observe(self.frame, [Track(1, "car", (0, 0, 3, 7), True)])

    def test_unsigned_edges_do_not_wrap_around(self) -> None:
        image = np.zeros((10, 200, 3), dtype=np.uint8)
        track = Track(1, "car", (np.uint8(150), 0, np.uint8(190), 8), 0.9)
        self.monitor.observe(Frame("demo", 0, 0, image), [track])
        self.assertAlmostEqual(self.monitor.line.states[1].x, 0.85)

    def test_null_violation_section(self) -> None:
        with self.assertRaisesRegex(ValueError, "violation"):
            Monitor({"violation": None})
