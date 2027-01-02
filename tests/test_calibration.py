import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from detect import Camera


class CalibrationTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "camera.json"
        self.config = {
            "stop_line": [[0.1, 0.5], [0.9, 0.5]],
            "approach_point": [0.4, 0.8],
            "signal_roi": [0.11, 0.13, 0.87, 0.91],
        }

    def load(self, **settings: object) -> Camera:
        self.path.write_text(json.dumps({**self.config, **settings}), encoding="utf-8")
        return Camera.load(self.path)

    def test_fractional_roi_covers_each_intersected_pixel(self) -> None:
        self.assertEqual(self.load().signal_bounds(10, 20), (1, 2, 9, 19))

    def test_full_frame_roi_keeps_last_row_and_column(self) -> None:
        camera = self.load(signal_roi=[0, 0, 1, 1])
        self.assertEqual(camera.signal_bounds(321, 217), (0, 0, 321, 217))

    def test_inverted_or_empty_signal_bounds_fail_calibration(self) -> None:
        for roi in ([0, 0, 0, 1], [0, 1, 1, 0], [1, 0, 0, 1]):
            with self.assertRaisesRegex(ValueError, "signal_roi"):
                self.load(signal_roi=roi)

    def test_approach_point_must_be_outside_dead_band(self) -> None:
        with self.assertRaisesRegex(ValueError, "approach_point"):
            self.load(approach_point=[0.5, 0.51], line_margin=0.03)

    def test_non_numeric_and_out_of_view_coordinates_are_rejected(self) -> None:
        for value in (True, "0.2", None, -0.1, 1.01):
            with self.assertRaisesRegex(ValueError, "stop_line"):
                self.load(stop_line=[[value, 0.5], [0.9, 0.5]])

    def test_collapsed_stop_line_fails_before_video_processing(self) -> None:
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.load(stop_line=[[0.3, 0.4], [0.3, 0.4]])

    def test_calibration_defaults_apply_only_to_absent_fields(self) -> None:
        camera = self.load()
        self.assertEqual((camera.margin, camera.max_gap_seconds), (0.005, 0.35))
        for field in ("line_margin", "max_gap_seconds"):
            with self.assertRaisesRegex(ValueError, field):
                self.load(**{field: None})

    def test_invalid_image_dimensions_in_signal_bounds(self) -> None:
        for size in ((0, 100), (100, -1)):
            with self.assertRaises(ValueError):
                self.load().signal_bounds(*size)

    def test_pixel_boundary_roundoff_in_signal_crop(self) -> None:
        camera = self.load(signal_roi=[0.29, 0.57, 0.55, 0.67])
        self.assertEqual(camera.signal_bounds(100, 100), (29, 57, 55, 67))

    def test_gap_boundary_includes_the_last_allowed_frame(self) -> None:
        self.assertEqual(self.load(max_gap_seconds=0.58).max_gap_frames(50), 29)
        self.assertEqual(self.load(max_gap_seconds=0.579999).max_gap_frames(50), 28)

    def test_invalid_fps_and_unrepresentable_gap(self) -> None:
        for fps in (0, -1, float("inf"), float("nan")):
            with self.subTest(fps=fps), self.assertRaisesRegex(ValueError, "frame rate"):
                self.load().max_gap_frames(fps)
        with self.assertRaisesRegex(ValueError, "max_gap_seconds"):
            self.load(max_gap_seconds=10).max_gap_frames(1e308)
        with self.assertRaisesRegex(ValueError, "max_gap_seconds"):
            self.load().max_gap_frames(1)
