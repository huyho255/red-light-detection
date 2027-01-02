import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from detect import Camera


class CameraTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "camera.json"
        self.example = Path(__file__).resolve().parents[1] / "camera.example.json"

    def test_utf8_bom(self) -> None:
        self.path.write_bytes(bytes.fromhex("efbbbf") + self.example.read_bytes())
        self.assertEqual(Camera.load(self.path), Camera.load(self.example))

    def test_duplicate_stop_line(self) -> None:
        text = self.example.read_text(encoding="utf-8")
        self.path.write_text('{"stop_line": null,' + text.split("{", 1)[1], encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate camera"):
            Camera.load(self.path)

    def test_oversized_gap(self) -> None:
        import json

        data = json.loads(self.example.read_text(encoding="utf-8"))
        data["max_gap_seconds"] = 10 ** 400
        self.path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "max_gap_seconds"):
            Camera.load(self.path)

    def test_preview_without_encoder(self) -> None:
        import cv2
        import numpy as np

        from detect import write_image

        target = self.path.with_suffix(".invalid")
        with self.assertRaisesRegex(OSError, "camera.invalid"):
            write_image(cv2, target, np.zeros((3, 3, 3), dtype=np.uint8))
