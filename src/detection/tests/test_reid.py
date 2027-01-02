import unittest
from unittest.mock import patch
import numpy as np
from scipy.optimize import linear_sum_assignment
from src.contracts import Track
from src.detection.reid import LostTrackMemory, extract_hsv_hist, hist_similarity, resolve_alias
from src.detection.tracking import KinematicTrackerBridge


def _make_frame(width: int, height: int, boxes: list[tuple[tuple[float, float, float, float], tuple[int, int, int]]]) -> np.ndarray:
    img = np.full((height, width, 3), 120, dtype=np.uint8)
    for (x1, y1, x2, y2), bgr in boxes:
        img[int(y1) : int(y2), int(x1) : int(x2)] = bgr
    return img


class ReidTest(unittest.TestCase):
    def test_stop_line_id_switch_recovered_across_3_frames(self):
        bridge = KinematicTrackerBridge()
        w, h = 1600, 1200
        orange = (20, 140, 245)

        b0 = (500.0, 800.0, 560.0, 900.0)
        b1 = (502.0, 740.0, 562.0, 840.0)
        b4 = (506.0, 620.0, 566.0, 720.0)

        t0 = bridge.update(0, [Track(285, "motorcycle", b0, 0.72)], [], w, h, image=_make_frame(w, h, [(b0, orange)]))
        self.assertEqual([t.track_id for t in t0], [285])

        t1 = bridge.update(1, [Track(285, "motorcycle", b1, 0.75)], [], w, h, image=_make_frame(w, h, [(b1, orange)]))
        self.assertEqual([t.track_id for t in t1], [285])

        # Mất dấu 2 frame (frame 2, 3), xuất hiện lại ở frame 4 với ID mới 294
        self.assertEqual(bridge.update(2, [], [], w, h), [])
        self.assertEqual(bridge.update(3, [], [], w, h), [])

        t4 = bridge.update(4, [Track(294, "motorcycle", b4, 0.74)], [], w, h, image=_make_frame(w, h, [(b4, orange)]))
        self.assertEqual([t.track_id for t in t4], [285])
        self.assertEqual(bridge.id_alias.get(294), 285)

    def test_returning_id_cannot_be_assigned_to_a_neighbour(self) -> None:
        memory = LostTrackMemory()
        aliases = {}
        original = Track(10, "car", (10., 10., 30., 30.), .8)
        neighbour = Track(11, "car", (12., 10., 32., 30.), .9)
        for frame_idx, tracks in enumerate(([original], [], [original, neighbour])):
            actual = memory.stitch_and_update(frame_idx, tracks, 100, 100, aliases)
        self.assertEqual(actual, [original, neighbour])
        self.assertNotIn(11, aliases)
        self.assertNotIn(10, memory.lost_state)
        self.assertEqual(memory.active_state[10]["hits"], 2)

    def test_reid_cost_columns_follow_original_candidate_order(self) -> None:
        memory = LostTrackMemory()
        aliases = {}
        previous = [
            Track(10, "car", (10., 10., 30., 30.), .8),
            Track(20, "motorcycle", (70., 70., 90., 90.), .8),
        ]
        incoming = [
            Track(99, "motorcycle", (72., 68., 92., 88.), .8),
            Track(98, "car", (12., 8., 32., 28.), .8),
            Track(97, "car", (150., 150., 170., 170.), .8),
        ]
        memory.stitch_and_update(0, previous, 200, 200, aliases)
        memory.stitch_and_update(1, [], 200, 200, aliases)
        with patch("src.detection.reid.linear_sum_assignment", wraps=linear_sum_assignment) as assign:
            tracks = memory.stitch_and_update(2, incoming, 200, 200, aliases)
        expected = 2.0 / max(20 * 1.35, 200 * .06) + 2.0 / max(20 * 2.1, 200 * .16)
        np.testing.assert_array_equal(
            assign.call_args.args[0], [[100., expected, 100.], [expected, 100., 100.]]
        )
        self.assertEqual([track.track_id for track in tracks], [10, 20, 97])
        self.assertEqual(aliases, {99: 20, 98: 10})

    def test_different_color_neighbor_not_hijacked(self):
        bridge = KinematicTrackerBridge()
        w, h = 1600, 1200
        red_shirt = (20, 20, 230)
        blue_shirt = (230, 30, 20)

        b0 = (600.0, 700.0, 660.0, 800.0)
        b2 = (605.0, 695.0, 665.0, 795.0)

        t0 = bridge.update(0, [Track(10, "motorcycle", b0, 0.75)], [], w, h, image=_make_frame(w, h, [(b0, red_shirt)]))
        self.assertEqual([t.track_id for t in t0], [10])

        self.assertEqual(bridge.update(1, [], [], w, h), [])

        t2 = bridge.update(2, [Track(11, "motorcycle", b2, 0.74)], [], w, h, image=_make_frame(w, h, [(b2, blue_shirt)]))
        self.assertEqual([t.track_id for t in t2], [11])
        self.assertNotIn(11, bridge.id_alias)

    def test_hsv_hist_does_not_mutate_image_and_handles_tiny_boxes(self):
        self.assertIsNone(extract_hsv_hist(None, (0.0, 0.0, 50.0, 50.0)))
        img = np.full((100, 100, 3), 90, dtype=np.uint8)
        img[10:60, 10:60] = (20, 140, 245)
        snapshot = img.copy()

        self.assertIsNone(extract_hsv_hist(img, (0.0, 0.0, 3.0, 3.0)))
        self.assertIsNone(extract_hsv_hist(img, (0.0, 0.0, 5.0, 5.0)))
        self.assertIsNone(extract_hsv_hist(img, (10.0, 10.0, 10.0, 30.0)))

        hist = extract_hsv_hist(img, (10.0, 10.0, 60.0, 60.0))
        np.testing.assert_array_equal(img, snapshot)
        self.assertIsNotNone(hist)
        self.assertEqual(hist.shape, (78,))
        self.assertEqual(hist.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(hist)), 1.0, places=5)
        self.assertIsNone(hist_similarity(hist, None))
        self.assertAlmostEqual(hist_similarity(hist, hist), 1.0, places=5)

    def test_reset_clears_reid_memory(self):
        bridge = KinematicTrackerBridge()
        w, h = 1600, 1200
        box = (100.0, 100.0, 200.0, 200.0)
        img = _make_frame(w, h, [(box, (20, 140, 245))])

        bridge.update(0, [Track(10, "car", box, 0.8)], [], w, h, image=img)
        bridge.update(1, [], [], w, h)
        self.assertIn(10, bridge.memory.lost_state)

        bridge.reset()
        self.assertIsInstance(bridge.memory, LostTrackMemory)
        self.assertEqual(bridge.memory.seen_ids, set())
        self.assertEqual(bridge.memory.active_state, {})
        self.assertEqual(bridge.memory.lost_state, {})
        self.assertEqual(bridge.id_alias, {})

        t_new = bridge.update(0, [Track(99, "car", box, 0.8)], [], w, h, image=img)
        self.assertEqual([t.track_id for t in t_new], [99])

    def test_multi_hop_alias_chain_and_no_self_loop(self):
        bridge = KinematicTrackerBridge()
        w, h = 1600, 1200
        orange = (20, 140, 245)

        b0 = (500.0, 800.0, 560.0, 900.0)
        b2 = (504.0, 770.0, 564.0, 870.0)
        b3 = (508.0, 680.0, 568.0, 780.0)
        b4 = (512.0, 590.0, 572.0, 690.0)

        self.assertEqual(
            [t.track_id for t in bridge.update(0, [Track(2, "motorcycle", b0, 0.75)], [], w, h, image=_make_frame(w, h, [(b0, orange)]))],
            [2],
        )
        self.assertEqual(bridge.update(1, [], [], w, h), [])

        # Frame 2: unconfirmed 5 được LostTrackMemory nối về gốc 2
        t2 = bridge.update(2, [], [(5, "motorcycle", b2, 0.62)], w, h, image=_make_frame(w, h, [(b2, orange)]))
        self.assertEqual([t.track_id for t in t2], [2])

        # Frame 3: unconfirmed 8 khớp prev_unconf (đã cập nhật về 2) -> trả về gốc 2
        t3 = bridge.update(3, [], [(8, "motorcycle", b3, 0.64)], w, h, image=_make_frame(w, h, [(b3, orange)]))
        self.assertEqual([t.track_id for t in t3], [2])
        self.assertEqual(resolve_alias(bridge.id_alias, 8), 2)

        # Frame 4: unconfirmed trùng ID 2 khớp lại chính 2 -> không sinh self-loop 2 -> 2
        t4 = bridge.update(4, [], [(2, "motorcycle", b4, 0.66)], w, h, image=_make_frame(w, h, [(b4, orange)]))
        self.assertEqual([t.track_id for t in t4], [2])
        self.assertNotIn(2, bridge.id_alias)
        self.assertTrue(all(k != v for k, v in bridge.id_alias.items()))

        # Kiểm tra nén đường đi & chống lặp vô hạn cho chuỗi sẵn có
        chain = {8: 5, 5: 2, 9: 9}
        self.assertEqual(resolve_alias(chain, 8), 2)
        self.assertEqual(chain[8], 2)
        self.assertEqual(resolve_alias(chain, 9), 9)
        self.assertNotIn(9, chain)
