import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from detect import Camera, draw_camera


class CameraPreviewGeometryTests(unittest.TestCase):
    def test_preview_uses_the_same_normalization_as_tracked_positions(self) -> None:
        camera = Camera((0.1, 0.65), (0.9, 0.65), (0.75, 0.85),
                        (0.1, 0.15, 0.2, 0.25), 0.005, 0.35)
        cv2 = Mock()
        frame = SimpleNamespace(shape=(100, 100, 3))
        draw_camera(cv2, frame, camera)
        self.assertEqual(cv2.line.call_args.args[1:3], ((10, 65), (90, 65)))
        self.assertEqual(cv2.circle.call_args.args[1], (75, 85))

    def test_frame_edge_points_use_the_last_visible_pixel(self) -> None:
        camera = Camera((0.0, 1.0), (1.0, 0.25), (0.99, 1.0),
                        (0.0, 0.0, 1.0, 1.0), 0.005, 0.35)
        cv2 = Mock()
        frame = SimpleNamespace(shape=(10, 20, 3))
        draw_camera(cv2, frame, camera)
        self.assertEqual(cv2.line.call_args.args[1:3], ((0, 9), (19, 2)))
        self.assertEqual(cv2.circle.call_args.args[1], (19, 9))
        self.assertEqual(cv2.rectangle.call_args.args[1:3], ((0, 0), (19, 9)))
