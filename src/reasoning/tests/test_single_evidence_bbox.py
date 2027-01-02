from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from src.contracts import Crossing, Evidence, Track
from src.reasoning import Reviewer
from src.reasoning.gemma_model import Bbox, GemmaModel


class SingleEvidenceBboxTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "frame.png"
        Image.new("RGB", (24, 24)).save(path)
        self.image_path = str(path)

    def evidence(self, bbox: Bbox) -> Evidence:
        track = Track(1, "car", bbox, 0.9)
        crossing = Crossing("clip:1:2", "clip", 2, 40, track, "red")
        return Evidence(crossing, (self.image_path,))

    def test_offscreen_or_inverted_box_does_not_run_model(self) -> None:
        for bbox in ((25, 25, 30, 30), (12, 12, 4, 4), (5, 5, 30, 30)):
            with (
                self.subTest(bbox=bbox),
                patch.object(GemmaModel, "_load_backend", return_value=(Mock(), Mock())) as load,
                patch.object(GemmaModel, "_run", return_value='{"context":"none","reason":"checked"}'),
                self.assertLogs("src.reasoning.reviewer", level="WARNING"),
            ):
                decision = Reviewer({"use_gemma": True}).evaluate(self.evidence(bbox))
            self.assertEqual(decision.verdict, "review")
            self.assertFalse(decision.used_model)
            load.assert_not_called()

    def test_box_touching_right_and_bottom_edges_is_valid(self) -> None:
        with (
            patch.object(GemmaModel, "_load_backend", return_value=(Mock(), Mock())),
            patch.object(GemmaModel, "_run", return_value='{"context":"none","reason":"checked"}'),
        ):
            decision = Reviewer({"use_gemma": True}).evaluate(
                self.evidence((1, 1, 24, 24))
            )
        self.assertEqual(decision.verdict, "candidate")
        self.assertTrue(decision.used_model)
