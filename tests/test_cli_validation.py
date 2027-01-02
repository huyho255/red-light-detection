import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from detect import main


class StandaloneCLIConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.video = Path(folder.name) / "clip.mp4"
        self.video.touch()
        self.camera = Path(__file__).resolve().parents[1] / "camera.example.json"
        self.output = Path(folder.name) / "out"
        self.capture = Mock()
        self.capture.read.return_value = (True, object())
        self.cv2 = SimpleNamespace(VideoCapture=Mock(return_value=self.capture))

    def args(self, flag: str, destination: Path) -> list[str]:
        return [
            "detect.py", str(self.video), "--camera", str(self.camera), flag,
            str(destination), "--ollama-host", "file:///invalid",
        ]

    def test_invalid_ollama_endpoint_fails_before_opening_video(self) -> None:
        stderr = io.StringIO()
        with (
            patch.dict("sys.modules", {"cv2": self.cv2}),
            patch("sys.argv", self.args("--output", self.output)),
            patch("sys.stderr", stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            main()
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("Ollama host", stderr.getvalue())
        self.cv2.VideoCapture.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_preview_does_not_require_ollama_configuration(self) -> None:
        preview = self.output.with_suffix(".png")
        with (
            patch.dict("sys.modules", {"cv2": self.cv2}),
            patch("sys.argv", self.args("--preview", preview)),
            patch("detect.draw_camera"),
            patch("detect.write_image") as write,
        ):
            self.assertEqual(main(), 0)
        write.assert_called_once()
        self.capture.release.assert_called_once()
