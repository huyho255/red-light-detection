import unittest

from src.calibration_timing import default_gap_frames, last_seek_index


class CaptureTimingTests(unittest.TestCase):
    def test_unknown_frame_count_keeps_first_frame_accessible(self) -> None:
        for count in (0, -1, float("nan"), float("inf")):
            with self.subTest(count=count):
                self.assertEqual(last_seek_index(count), 0)

    def test_seek_uses_zero_based_index_and_qt_int_limit(self) -> None:
        self.assertEqual(last_seek_index(12), 11)
        self.assertEqual(last_seek_index(2 ** 40), 2 ** 31 - 1)

    def test_unusable_fps_uses_same_fallback_as_absent_fps(self) -> None:
        for fps in (0, -1, float("nan"), float("inf")):
            with self.subTest(fps=fps):
                self.assertEqual(default_gap_frames(fps), 10)
        self.assertEqual(default_gap_frames(25), 16)
        self.assertEqual(default_gap_frames(1), 2)
