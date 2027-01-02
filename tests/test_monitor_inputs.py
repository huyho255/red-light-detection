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
