import json
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2
import numpy as np

from detect import Camera, analyze


class VideoTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name) / "events"
        self.args = Namespace(output=self.output, weights="local", device="cpu",
                              gemma_model="demo", ollama_host="http://localhost", timeout=5)
        self.camera = Camera.load(Path(__file__).resolve().parents[1] / "camera.example.json")
        self.image = np.zeros((100, 100, 3), np.uint8)
        self.capture = Mock()
        self.capture.get.return_value = 10
        self.capture.read.return_value = (False, None)
        self.yolo = Mock()
        self.model = self.yolo.return_value
        self.model.names = {0: "person", 1: "car"}
        self.model.track.return_value = [Namespace(boxes=None)]

    def analyze_clip(self) -> dict[str, int]:
        with patch.dict("sys.modules", {"ultralytics": Namespace(YOLO=self.yolo)}):
            return analyze(cv2, self.capture, self.image, self.camera, self.args)

    def log(self) -> list[dict]:
        text = (self.output / "events.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]

    def test_invalid_frame_rates_stop_before_model_loading(self) -> None:
        for fps in (0, -1, float("nan"), float("inf")):
            self.capture.get.return_value = fps
            with self.assertRaisesRegex(ValueError, "frame rate"):
                self.analyze_clip()
        self.yolo.assert_not_called()

    def test_weights_without_vehicle_classes_fail_before_output(self) -> None:
        self.model.names = {0: "person"}
        with self.assertRaisesRegex(ValueError, "vehicle class"):
            self.analyze_clip()
        self.assertFalse(self.output.exists())

    def test_short_clips_without_tracks_write_an_empty_log(self) -> None:
        self.assertEqual(sum(self.analyze_clip().values()), 0)
        self.assertEqual(self.log(), [])
        self.model.track.assert_called_once()

    def test_tracking_filters_out_pedestrians_and_preserves_ids(self) -> None:
        self.analyze_clip()
        options = self.model.track.call_args.kwargs
        self.assertEqual(options["classes"], [1])
        self.assertTrue(options["persist"])
        self.assertEqual(options["tracker"], "bytetrack.yaml")

    def test_unassigned_detections_do_not_create_events(self) -> None:
        self.model.track.return_value = [Namespace(boxes=Namespace(id=None))]
        self.analyze_clip()
        self.assertFalse(self.log())

    def test_existing_run_directory_protects_earlier_results(self) -> None:
        self.output.mkdir()
        log = self.output / "events.jsonl"
        log.write_bytes(b"previous")
        with self.assertRaises(FileExistsError):
            self.analyze_clip()
        self.assertEqual(log.read_bytes(), b"previous")

    def test_unencodable_lamp_crop_stops_before_tracking(self) -> None:
        with patch.object(cv2, "imencode", return_value=(False, None)):
            with self.assertRaisesRegex(OSError, "signal crop"):
                self.analyze_clip()
        self.model.track.assert_not_called()

    def test_interpolated_crossing_time_matches_saved_frame_pair(self) -> None:
        def result(bottom: int) -> list[Namespace]:
            boxes = Mock()
            boxes.xyxy.cpu.return_value.tolist.return_value = [[35, 20, 55, bottom]]
            boxes.id.cpu.return_value.tolist.return_value = [9]
            boxes.cls.cpu.return_value.tolist.return_value = [1]
            return [Namespace(boxes=boxes)]

        self.capture.read.side_effect = [(True, self.image.copy()), (False, None)]
        self.model.track.side_effect = [result(76), result(56)]
        with patch("detect.read_signal", return_value={"before": "red", "after": "red"}):
            self.assertEqual(self.analyze_clip()["red_light_candidate"], 1)
        event, = self.log()
        self.assertEqual(event["video_seconds"], 0.05)
        self.assertEqual((event["before_frame"], event["after_frame"]), (0, 1))

    def test_invalid_frame_gap_before_expensive_model_loading(self) -> None:
        self.capture.get.return_value = 1
        with self.assertRaisesRegex(ValueError, "max_gap_seconds"):
            self.analyze_clip()
        self.yolo.assert_not_called()

    def test_overflow_in_frame_gap_conversion(self) -> None:
        self.capture.get.return_value = 1e308
        from dataclasses import replace

        self.camera = replace(self.camera, max_gap_seconds=10)
        with self.assertRaisesRegex(ValueError, "max_gap_seconds"):
            self.analyze_clip()

    def test_signal_crop_geometry_is_reused_until_frame_dimensions_change(self) -> None:
        wide = np.zeros((80, 160, 3), np.uint8)
        frames = (self.image.copy(), wide, wide.copy(), self.image.copy())
        self.capture.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
        real_bounds = Camera.signal_bounds
        with patch.object(Camera, "signal_bounds", autospec=True, side_effect=real_bounds) as bounds:
            self.assertEqual(sum(self.analyze_clip().values()), 0)
        self.assertEqual(
            [call.args[1:] for call in bounds.call_args_list],
            [(100, 100), (160, 80), (100, 100)],
        )
        self.assertEqual(self.model.track.call_count, 5)
