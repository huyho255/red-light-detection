import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from detect import Camera
from src.integration.video import VideoOptions, read_config, run_video


class ConfigIOTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "config.json"

    def test_duplicate_direction_is_not_silently_overwritten(self) -> None:
        self.path.write_text('{"direction":"up","direction":"down"}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate configuration key: 'direction'"):
            read_config(self.path)

    def test_duplicate_nested_roi_fails_before_run_directory_or_capture(self) -> None:
        self.path.write_text(
            '{"violation":{"light_roi":[0,0,1,1],"light_roi":[0,0.5,1,1]}}',
            encoding="utf-8",
        )
        output = self.root / "run"
        options = VideoOptions(self.root / "traffic.mp4", self.path, output, False)
        with patch("src.integration.video.open_video") as capture:
            with self.assertRaisesRegex(ValueError, "duplicate configuration key: 'light_roi'"):
                run_video(options)
        capture.assert_not_called()
        self.assertFalse(output.exists())

    def test_same_field_in_separate_module_objects_is_valid(self) -> None:
        expected = {"detection": {"direction": "up"}, "violation": {"direction": "up"}}
        self.path.write_text(json.dumps(expected), encoding="utf-8-sig")
        self.assertEqual(read_config(self.path), expected)

    def test_standalone_diagnostics_are_preserved_with_the_shared_parser(self) -> None:
        cases = (
            ('{"stop_line": [], "stop_line": []}', "duplicate camera configuration key"),
            ('{"extra": {"x": 1, "x": 2}}', "duplicate camera configuration key"),
            ('[]', "camera config must be a JSON object"),
        )
        for text, message in cases:
            with self.subTest(message=message, text=text):
                self.path.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError) as raised:
                    Camera.load(self.path)
                self.assertEqual(str(raised.exception), message)

    def test_pipeline_nonobject_diagnostic_is_preserved(self) -> None:
        self.path.write_text("[]", encoding="utf-8")
        with self.assertRaises(ValueError) as raised:
            read_config(self.path)
        self.assertEqual(str(raised.exception), f"read_config: expected JSON object in {self.path}")
