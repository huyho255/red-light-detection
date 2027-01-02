import json
import unittest
from pathlib import Path

import numpy as np

from src.contracts import Frame, Track
from src.integration.pipeline import analyze_frames, load_modules

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "config.json"
POSITIONS = (80, 70, 60, 40, 30, 20)


def build_frame(index: int, color: tuple[int, int, int]) -> Frame:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[2:30, 80:95] = color
    return Frame("demo", index, index * 40, image)


class SystemCheck(unittest.TestCase):
    def test_two_vehicles_cross_on_different_signals(self) -> None:
        modules = load_modules(json.loads(CONFIG.read_text(encoding="utf-8")))

        def infer(frame: Frame) -> list[Track]:
            bottom = POSITIONS[max(0, frame.index - 2)]
            second = Track(8, "truck", (65, bottom - 15, 75, bottom), 0.9)
            return [*synthetic_inference(frame), second]

        modules.detector.infer = infer
        frames = [
            build_frame(i, (0, 0, 255) if i < 4 else (0, 255, 0))
            for i in range(len(POSITIONS))
        ]
        decisions = analyze_frames(frames, modules)
        self.assertEqual(
            [(item.event_id, item.verdict) for item in decisions],
            [("demo:7:3", "candidate"), ("demo:8:5", "clear")],
        )

    def test_signal_colors_reach_the_correct_review_queue(self) -> None:
        cases = (
            ("red", (0, 0, 255), "candidate"),
            ("green", (0, 255, 0), "clear"),
            ("yellow", (0, 255, 255), "review"),
            ("dark", (0, 0, 0), "review"),
        )
        for signal, color, verdict in cases:
            with self.subTest(signal=signal):
                modules = load_modules(json.loads(CONFIG.read_text(encoding="utf-8")))
                modules.detector.infer = synthetic_inference
                frames = [build_frame(index, color) for index in range(len(POSITIONS))]
                decisions = analyze_frames(frames, modules)
                self.assertEqual([item.verdict for item in decisions], [verdict])
                self.assertFalse(decisions[0].used_model)


def synthetic_inference(frame: Frame) -> list[Track]:
    bottom = POSITIONS[frame.index]
    return [Track(7, "car", (40, bottom - 15, 60, bottom), 0.9)]
