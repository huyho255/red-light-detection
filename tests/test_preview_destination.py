import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from detect import main


class PreviewDestinationTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.video = self.root / "clip.mp4"
        self.video.write_bytes(b"original video")
        self.camera = self.root / "camera.json"
        example = Path(__file__).resolve().parents[1] / "camera.example.json"
        self.camera.write_bytes(example.read_bytes())
        self.capture = Mock()
        self.capture.read.return_value = (True, object())
        self.cv2 = SimpleNamespace(VideoCapture=Mock(return_value=self.capture))

    def rejected_preview(self, preview: Path) -> None:
        original = preview.read_bytes()
        args = ["detect.py", str(self.video), "--camera", str(self.camera), "--preview", str(preview)]
        stderr = io.StringIO()
        self.capture.reset_mock()
        with (
            patch.dict("sys.modules", {"cv2": self.cv2}),
            patch("sys.argv", args),
            patch("sys.stderr", stderr),
            patch("detect.draw_camera") as draw,
            patch("detect.write_image") as write,
            self.assertRaises(SystemExit) as raised,
        ):
            main()
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("must not overwrite", stderr.getvalue())
        self.assertEqual(preview.read_bytes(), original)
        draw.assert_not_called()
        write.assert_not_called()
        self.capture.release.assert_called_once()

    def test_preview_cannot_overwrite_either_input(self) -> None:
        for path in (self.video, self.camera):
            with self.subTest(path=path.name):
                self.rejected_preview(path)

    def test_preview_cannot_overwrite_input_via_symlink_or_hardlink(self) -> None:
        symlink = self.root / "preview.png"
        symlink.symlink_to(self.video)
        hardlink = self.root / "preview2.png"
        hardlink.hardlink_to(self.camera)
        for path in (symlink, hardlink):
            with self.subTest(path=path.name):
                self.rejected_preview(path)
