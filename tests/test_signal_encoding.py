import json
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2
import numpy as np

from detect import Camera, analyze


class SignalEncodingTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name) / "events"
        self.args = Namespace(
            output=self.output, weights="local", device="cpu", gemma_model="demo",
            ollama_host="http://localhost", timeout=5,
        )
        self.camera = Camera.load(Path(__file__).resolve().parents[1] / "camera.example.json")
        self.capture = Mock()
        self.capture.get.return_value = 10
        self.model = Mock()
        self.model.names = {1: "car"}
        self.yolo = Mock(return_value=self.model)

    def run_frames(self, frames: list[np.ndarray]) -> dict[str, int]:
        self.capture.read.side_effect = [(True, frame) for frame in frames[1:]] + [(False, None)]
        with patch.dict("sys.modules", {"ultralytics": Namespace(YOLO=self.yolo)}):
            return analyze(cv2, self.capture, frames[0], self.camera, self.args)

    @staticmethod
    def result(bottom: int, ids: tuple[int, ...] = (9,)) -> list[Namespace]:
        boxes = Mock()
        boxes.xyxy.cpu.return_value.tolist.return_value = [[35, 20, 55, bottom] for _ in ids]
        boxes.id.cpu.return_value.tolist.return_value = list(ids)
        boxes.cls.cpu.return_value.tolist.return_value = [1] * len(ids)
        return [Namespace(boxes=boxes)]

    @staticmethod
    def frames(values: tuple[int, ...]) -> list[np.ndarray]:
        return [np.full((100, 100, 3), value, dtype=np.uint8) for value in values]

    def test_empty_frames_only_validate_the_encoder_once(self) -> None:
        self.model.track.return_value = [Namespace(boxes=None)]
        frames = self.frames(tuple(range(12)))
        with patch.object(cv2, "imencode", wraps=cv2.imencode) as encode:
            self.assertEqual(sum(self.run_frames(frames).values()), 0)
        self.assertEqual(encode.call_count, 1)
        self.assertEqual(self.model.track.call_count, 12)

    def test_retained_approach_and_crossing_keep_original_signal_pixels(self) -> None:
        frames = self.frames((10, 20, 30, 40))
        detections = iter((
            [Namespace(boxes=None)], self.result(76), self.result(66), self.result(56),
        ))

        def infer(frame, **options):
            frame[:] = 0  # an inference backend must not change saved signal evidence
            return next(detections)

        self.model.track.side_effect = infer
        with (
            patch.object(cv2, "imencode", wraps=cv2.imencode) as encode,
            patch("detect.read_signal", return_value={"before": "red", "after": "red"}),
        ):
            self.assertEqual(self.run_frames(frames)["red_light_candidate"], 1)
        self.assertEqual(encode.call_count, 3)
        event = json.loads((self.output / "events.jsonl").read_text())
        self.assertEqual((event["before_frame"], event["after_frame"]), (1, 3))
        for name, expected in zip(event["signal_images"], (20, 40), strict=True):
            image = cv2.imread(str(self.output / name))
            self.assertIsNotNone(image)
            self.assertTrue(np.all(image == expected))
            ok, png = cv2.imencode(".png", np.full_like(image, expected))
            self.assertTrue(ok)
            self.assertEqual((self.output / name).read_bytes(), png.tobytes())

    def test_two_crossings_in_one_frame_share_the_encoded_crop(self) -> None:
        frames = self.frames((10, 20))
        self.model.track.side_effect = [
            self.result(76, (9, 10)), self.result(56, (9, 10)),
        ]
        with (
            patch.object(cv2, "imencode", wraps=cv2.imencode) as encode,
            patch("detect.read_signal", return_value={"before": "green", "after": "green"}),
        ):
            self.assertEqual(self.run_frames(frames)["non_red"], 2)
        self.assertEqual(encode.call_count, 2)
        events = [json.loads(line) for line in (self.output / "events.jsonl").read_text().splitlines()]
        for position in (0, 1):
            self.assertEqual(
                (self.output / events[0]["signal_images"][position]).read_bytes(),
                (self.output / events[1]["signal_images"][position]).read_bytes(),
            )


    def test_tracked_vehicles_already_past_line_need_no_signal_encodes(self) -> None:
        self.model.track.return_value = self.result(56, (9, 10))
        frames = self.frames(tuple(range(12)))
        with patch.object(cv2, "imencode", wraps=cv2.imencode) as encode:
            self.assertEqual(sum(self.run_frames(frames).values()), 0)
        self.assertEqual(encode.call_count, 1)
        self.assertEqual(self.model.track.call_count, 12)

    def test_later_required_signal_crop_still_reports_encoding_failure(self) -> None:
        self.model.track.side_effect = [[Namespace(boxes=None)], self.result(76)]
        frames = self.frames((10, 20, 30))
        first = cv2.imencode(".png", frames[0][8:23, 83:89])
        with (
            patch.object(cv2, "imencode", side_effect=[first, (False, None)]) as encode,
            self.assertRaisesRegex(OSError, "could not encode the signal crop"),
        ):
            self.run_frames(frames)
        self.assertEqual(encode.call_count, 2)
        self.assertEqual(self.model.track.call_count, 2)
        self.assertEqual((self.output / "events.jsonl").read_text(), "")
