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
