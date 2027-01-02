import json
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from detect import Camera, record_crossing


class EvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name)
        self.args = Namespace(output=self.output, gemma_model="demo", ollama_host="http://localhost", timeout=5)
        self.camera = Camera.load(Path(__file__).resolve().parents[1] / "camera.example.json")
        self.image = np.zeros((100, 180, 3), np.uint8)
        mock = patch("detect.read_signal", return_value={"before": "red", "after": "red"})
        self.read = mock.start()
        self.addCleanup(mock.stop)

    def record(self, track: int = 7) -> dict:
        return record_crossing(
            cv2, self.args, self.camera, self.image, (20, 25, 60, 80), track,
            "car", (b"first", b"last"), {"before_frame": 3, "after_frame": 6},
        )

    def test_two_red_crops_produce_a_candidate(self) -> None:
        event = self.record()
        self.assertEqual(event["status"], "red_light_candidate")
        self.assertEqual(event["signal"], self.read.return_value)

    def test_phase_changes_require_manual_review(self) -> None:
        for before, after in [("green", "red"), ("red", "yellow"), ("yellow", "green")]:
            self.read.return_value = {"before": before, "after": after}
            self.assertEqual(self.record()["status"], "uncertain")

    def test_unreadable_crops_never_clear_a_vehicle(self) -> None:
        for color in ("red", "green", "unknown"):
            self.read.return_value = {"before": "unknown", "after": color}
            self.assertEqual(self.record()["status"], "uncertain")

    def test_stable_yellow_and_green_are_non_red(self) -> None:
        for color in ("yellow", "green"):
            self.read.return_value = {"before": color, "after": color}
            self.assertEqual(self.record()["status"], "non_red")

    def test_evidence_crops_preserve_chronological_bytes(self) -> None:
        paths = self.record()["signal_images"]
        self.assertEqual([(self.output / p).read_bytes() for p in paths], [b"first", b"last"])
        self.read.assert_called_once_with("http://localhost", "demo", b"first", b"last", 5)

    def test_context_annotations_leave_source_pixels_untouched(self) -> None:
        original = self.image.copy()
        path = self.output / self.record()["image"]
        np.testing.assert_array_equal(self.image, original)
        self.assertGreater(cv2.imread(str(path)).max(), 0)

    def test_simultaneous_tracks_keep_separate_evidence(self) -> None:
        events = [self.record(track) for track in (5, 9)]
        paths = {name for event in events for name in [event["image"], *event["signal_images"]]}
        self.assertEqual(len(paths), 6)
        self.assertEqual(paths, {file.name for file in self.output.iterdir()})

    def test_inference_failure_preserves_review_material(self) -> None:
        self.read.side_effect = RuntimeError("offline")
        event = self.record()
        self.assertEqual(event["status"], "inference_error")
        self.assertEqual(event["error"], "offline")
        self.assertTrue((self.output / event["image"]).is_file())
        self.assertNotIn("signal", event)

    def test_event_metadata_survives_json_round_trip(self) -> None:
        event = json.loads(json.dumps(self.record(123)))
        self.assertEqual((event["track_id"], event["vehicle"], event["model"]), (123, "car", "demo"))
        self.assertEqual((event["before_frame"], event["after_frame"]), (3, 6))

    def test_failed_context_write_stops_inference(self) -> None:
        with patch("detect.write_image", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.record()
        self.read.assert_not_called()
