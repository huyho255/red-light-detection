import unittest
from unittest.mock import patch
import numpy as np
from scipy.optimize import linear_sum_assignment
from src.contracts import Track
from src.detection.tracking import KinematicTrackerBridge, box_iou, collect
from .fixtures import model, NAMES


def run(*rows):
    return collect(model(rows).track(), NAMES, 100, 100, 0.35)


class TrackingTest(unittest.TestCase):
    def test_names(self):
        actual = run((0, 1, 0.5), (1, 5, 0.5), (2, 3, 0.5), (3, 7, 0.5), (4, 2, 0.9), (5, 88, 0.9))
        self.assertEqual([t.category for t in actual], ["truck", "motorcycle", "car", "bus"])

    def test_threshold(self):
        self.assertEqual([t.track_id for t in run((1, 1, 0.349), (2, 1, 0.35), (3, 1, 0.351))], [2, 3])

    def test_no_id_or_box(self):
        self.assertEqual(run(), [])
        m = model([(0, 1, 0.8)])
        for field in ["id", "boxes"]:
            if field == "id":
                m.track.return_value[0].boxes.id = None
            else:
                m.track.return_value[0].boxes = None
            self.assertEqual(collect(m.track(), NAMES, 100, 100, 0.35), [])

    def test_best_unique(self):
        self.assertEqual(
            [(t.track_id, t.score) for t in run((5, 3, 0.9), (2, 3, 0.5), (5, 7, 0.8), (2, 3, 0.7))],
            [(2, 0.7), (5, 0.9)],
        )

    def test_clip(self):
        self.assertEqual(run((2, 1, 0.9, [-5, -10, 112, 140]))[0].bbox, (0, 0, 100, 100))

    def test_bad_box(self):
        for box in [
            [5, 0, 5, 30],
            [10, 9, 1, 9],
            [1, 3, 2, 2],
            [101, 1, 110, 2],
            [0, 0, float("nan"), 10],
            [0, 0, 2, float("inf")],
        ]:
            self.assertFalse(run((5, 1, 0.9, box)))

    def test_invalid_fields(self):
        for value in [-1, 1.1, float("nan"), float("inf")]:
            self.assertFalse(run((0, 3, value)))
            self.assertFalse(run((value, 3, 0.8)))

    def test_tentative_overlap_reuses_both_metrics(self) -> None:
        active = Track(10, "car", (10., 10., 50., 50.), .9)
        cases = [
            ((70., 70., 90., 90.), [10, 11], 2),
            ((12., 12., 22., 22.), [10], 1),
            ((10., 10., 50., 50.), [10], 1),
        ]
        for bbox, expected_ids, expected_calls in cases:
            with self.subTest(bbox=bbox), patch(
                "src.detection.tracking.box_iou", wraps=box_iou
            ) as overlap:
                actual = KinematicTrackerBridge().update(
                    0, [active], [(11, "car", bbox, .8)], 100, 100
                )
            self.assertEqual([tr.track_id for tr in actual], expected_ids)
            self.assertEqual(overlap.call_count, expected_calls)

    def test_kinematic_assignment_retains_exact_costs(self) -> None:
        bridge = KinematicTrackerBridge()
        initial = [
            (10, "car", (10., 10., 30., 30.), .9),
            (11, "bus", (70., 70., 90., 90.), .8),
        ]
        incoming = [
            (12, "car", (12., 8., 32., 28.), .9),
            (13, "bus", (72., 68., 92., 88.), .8),
        ]
        bridge.update(0, [], initial, 100, 100)
        with patch(
            "src.detection.tracking.linear_sum_assignment",
            wraps=linear_sum_assignment,
        ) as assign:
            tracks = bridge.update(1, [], incoming, 100, 100)
        expected_cost = 2.0 / max(20 * 1.2, 100 * .05) + 2.0 / max(20 * 1.9, 100 * .14)
        np.testing.assert_array_equal(
            assign.call_args.args[0], [[expected_cost, 10.0], [10.0, expected_cost]]
        )
        self.assertEqual([tr.track_id for tr in tracks], [10, 11])

    def test_confirmed_id_is_not_reused_for_new_tentative_track(self) -> None:
        bridge = KinematicTrackerBridge()
        start_box = (10., 10., 30., 30.)
        confirmed = Track(10, "car", (70., 10., 90., 30.), .75)
        nearby_new_car = Track(11, "car", start_box, .85)
        bridge.update(0, [], [(10, "car", start_box, .8)], 100, 100)
        actual = bridge.update(1, [confirmed], [
            (11, "car", start_box, .85)
        ], 100, 100)
        self.assertEqual(actual, [confirmed, nearby_new_car])
        self.assertNotIn(11, bridge.id_alias)

    def test_tentative_alias_does_not_replace_confirmed_box(self) -> None:
        bridge = KinematicTrackerBridge()
        old_box = (10., 10., 30., 30.)
        bridge.id_alias[11] = 10
        confirmed = Track(10, "car", (70., 10., 90., 30.), .75)
        actual = bridge.update(
            1, [confirmed], [(11, "car", old_box, .85)], 100, 100
        )
        self.assertEqual(actual, [confirmed])

    def test_kinematic_bridge_and_ghost_suppression(self):
        bridge = KinematicTrackerBridge()
        # Khung 0: phát hiện chưa xác nhận với độ tin cậy cao ở camera FPS thấp
        t0 = bridge.update(0, [], [(50, "motorcycle", (180.0, 880.0, 240.0, 990.0), 0.62)], 1600, 1200)
        self.assertEqual([t.track_id for t in t0], [50])
        # Khung 1: xe dịch chuyển nhanh không còn IoU, ByteTrack cấp ID tạm 55 -> nối về ID 50
        t1 = bridge.update(1, [], [(55, "motorcycle", (195.0, 780.0, 255.0, 885.0), 0.65)], 1600, 1200)
        self.assertEqual([t.track_id for t in t1], [50])
        # Khử hộp bóng mờ thân trên người lái trùng xe máy thật phía dưới
        real_bike = Track(10, "motorcycle", (300.0, 820.0, 370.0, 940.0), 0.60)
        ghost_rider = Track(11, "motorcycle", (310.0, 720.0, 380.0, 840.0), 0.32)
        cleaned = bridge.update(2, [real_bike, ghost_rider], [], 1600, 1200)
        self.assertEqual([t.track_id for t in cleaned], [10])
