import unittest
from unittest.mock import patch

from src.contracts import Crossing, Evidence, Track
from src.reasoning import Reviewer


class DisabledGemmaConfigTests(unittest.TestCase):
    def test_baseline_accepts_shared_numeric_detector_device(self) -> None:
        track = Track(1, "car", (1, 1, 5, 5), 0.9)
        crossing = Crossing("clip:1:2", "clip", 2, 40, track, "red")
        config = {"use_gemma": False, "device": 0}
        with patch("src.reasoning.reviewer.GemmaModel") as model:
            decision = Reviewer(config).evaluate(Evidence(crossing))
        self.assertEqual(decision.verdict, "candidate")
        self.assertFalse(decision.used_model)
        model.assert_not_called()

    def test_disabled_model_ignores_unused_model_settings(self) -> None:
        track = Track(1, "car", (1, 1, 5, 5), 0.9)
        crossing = Crossing("clip:1:2", "clip", 2, 40, track, "green")
        config = {"use_gemma": False, "model_id": None, "timeout": 0}
        decision = Reviewer(config).evaluate(Evidence(crossing))
        self.assertEqual(decision.verdict, "clear")
        self.assertFalse(decision.used_model)

    def test_enabled_model_still_validates_model_settings(self) -> None:
        for config in (
            {"use_gemma": True, "device": 0},
            {"use_gemma": True, "model_id": None},
            {"use_gemma": True, "timeout": 0},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                Reviewer(config)
