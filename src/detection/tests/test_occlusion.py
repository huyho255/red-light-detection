import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.contracts import Frame, Track
from src.detection.occlusion import OcclusionBridge, follow


class OcclusionTest(unittest.TestCase):
    def setUp(self):
        self.bridge = OcclusionBridge()
        self.patch = np.random.default_rng(82).integers(0, 255, (70, 60, 3), dtype=np.uint8)
        self.back = Track(12, "motorcycle", (72, 130, 136, 252), 0.7)

    def step(self, n, video="example", visible=False, still=False, blank=False, duplicate=False):
        im = np.zeros((260, 260, 3), dtype=np.uint8)
        top = 120 if still else 120 - 6 * n
        if not blank:
            im[top - 20 : top + 50, 100:160] = self.patch
        tracks = [self.back]
        if visible or duplicate:
            tracks.append(Track(7 if visible else 13, "motorcycle", (100, top, 160, top + 100), 0.8))
        return self.bridge.update(Frame(video, n, n * 60, im), tracks)

    def prime(self, **kw):
        for i in range(4):
            self.assertEqual(self.step(i, visible=True, **kw), [])

    def test_flow_without_occluders_skips_unused_full_mask_scan(self) -> None:
        before = np.zeros((260, 260), dtype=np.uint8)
        after = np.zeros_like(before)
        texture = self.patch[:, :, 0]
        before[100:170, 100:160] = texture
        after[94:164, 100:160] = texture
        bike = Track(7, "motorcycle", (100, 120, 160, 220), .8)
        with patch("src.detection.occlusion.np.count_nonzero", wraps=np.count_nonzero) as scan:
            recovered = follow(before, after, bike)
        self.assertIsNotNone(recovered)
        self.assertEqual(recovered.track_id, bike.track_id)
        self.assertAlmostEqual(recovered.bbox[3], 214, delta=1)
        scan.assert_not_called()

    def test_incomplete_optical_flow_estimates_are_not_tracks(self) -> None:
        gray = np.zeros((260, 260), dtype=np.uint8)
        points = np.arange(40, dtype=np.float32).reshape(20, 1, 2)
        status = np.ones((20, 1), dtype=np.uint8)
        valid = (points, status, None)
        for calls in (
            [(None, None, None)],
            [(points, None, None)],
            [valid, (None, None, None)],
            [valid, (points, None, None)],
        ):
            with (
                self.subTest(calls=len(calls)),
                patch("cv2.goodFeaturesToTrack", return_value=points),
                patch("cv2.calcOpticalFlowPyrLK", side_effect=calls),
            ):
                self.assertIsNone(follow(gray, gray, self.back))
        with (
            patch("cv2.goodFeaturesToTrack", return_value=points),
            patch("cv2.calcOpticalFlowPyrLK", return_value=valid),
            patch("cv2.estimateAffinePartial2D", return_value=(np.eye(2, 3), None)),
        ):
            self.assertIsNone(follow(gray, gray, self.back))

    def test_recover_moving_bike_and_expire(self):
        self.prime()
        for i in range(4, 9):
            actual = self.step(i)
            self.assertEqual([t.track_id for t in actual], [7])
            self.assertAlmostEqual(actual[0].bbox[3], 220 - 6 * i, delta=1)
        self.assertFalse(self.step(9))

    def test_no_static_or_unseen_motion(self):
        self.prime(still=True)
        self.assertFalse(self.step(4, still=True))
        self.prime()
        self.assertFalse(self.step(4, blank=True))

    def test_skip_duplicate_and_reacquired_tracks(self):
        self.prime()
        self.assertFalse(self.step(4, duplicate=True))
        self.prime()
        self.assertTrue(self.step(4))
        self.assertFalse(self.step(5, visible=True))

    def test_cut_or_gap_resets_history(self):
        self.prime()
        self.assertFalse(self.step(4, video="another"))
        self.prime()
        self.assertFalse(self.step(5))

    def test_occluder_mask_prevents_drifting_onto_adjacent_bike(self):
        target_patch = np.random.default_rng(101).integers(0, 255, (70, 60, 3), dtype=np.uint8)
        occluder_patch = np.random.default_rng(202).integers(0, 255, (95, 52, 3), dtype=np.uint8)
        occluder = Track(12, "motorcycle", (88, 110, 148, 220), 0.7)

        def make_frame(n):
            im = np.zeros((260, 260, 3), dtype=np.uint8)
            top = 120 - 6 * n
            im[top - 20 : top + 50, 100:160] = target_patch
            im[120:215, 92:144] = occluder_patch
            return Frame("adjacent", n, n * 60, im), top

        for n in range(4):
            frame, top = make_frame(n)
            target = Track(7, "motorcycle", (100, top, 160, top + 100), 0.8)
            self.assertEqual(self.bridge.update(frame, [occluder, target]), [])

        for n in range(4, 7):
            frame, top = make_frame(n)
            actual = self.bridge.update(frame, [occluder])
            self.assertEqual([t.track_id for t in actual], [7])
            self.assertAlmostEqual(actual[0].bbox[3], top + 100, delta=1.5)

    def test_stepwise_chaining_fallback_across_frames(self):
        occluder = Track(12, "motorcycle", (72, 120, 136, 200), 0.7)
        ref_gray = None
        ref_track = None

        for n in range(4):
            top = 180 - 22 * n
            im = np.zeros((260, 260, 3), dtype=np.uint8)
            im[top - 12 : top + 28, 100:160] = self.patch[:40, :]
            target = Track(7, "motorcycle", (100, top, 160, top + 40), 0.8)
            self.assertEqual(self.bridge.update(Frame("chain", n, n * 60, im), [occluder, target]), [])
            if n == 3:
                ref_gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                ref_track = target

        for n in (4, 5, 6):
            top = 180 - 22 * n
            im = np.zeros((260, 260, 3), dtype=np.uint8)
            im[top - 12 : top + 28, 100:160] = self.patch[:40, :]
            if n >= 5:
                gray_n = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                self.assertIsNone(follow(ref_gray, gray_n, ref_track, [occluder.bbox]))
            actual = self.bridge.update(Frame("chain", n, n * 60, im), [occluder])
            self.assertEqual([t.track_id for t in actual], [7])
            self.assertAlmostEqual(actual[0].bbox[3], top + 40, delta=1.5)

    def test_occlusion_does_not_mutate_frame_image(self):
        for n in range(4):
            im = np.zeros((260, 260, 3), dtype=np.uint8)
            top = 120 - 6 * n
            im[top - 20 : top + 50, 100:160] = self.patch
            before = im.copy()
            target = Track(7, "motorcycle", (100, top, 160, top + 100), 0.8)
            self.assertEqual(
                self.bridge.update(Frame("immutable", n, n * 60, im), [self.back, target]),
                [],
            )
            self.assertTrue(np.array_equal(im, before))

        for n in (4, 5):
            im = np.zeros((260, 260, 3), dtype=np.uint8)
            top = 120 - 6 * n
            im[top - 20 : top + 50, 100:160] = self.patch
            before = im.copy()
            actual = self.bridge.update(Frame("immutable", n, n * 60, im), [self.back])
            self.assertTrue(np.array_equal(im, before))
            self.assertEqual([t.track_id for t in actual], [7])
