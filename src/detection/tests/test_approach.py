"""Kiểm tra vùng cắt, trùng hộp và bám xe khi không còn hộp YOLO."""

import unittest
from unittest.mock import patch
import numpy as np
from src.contracts import Frame, Track
from src.detection import Detector
from src.detection.approach import ShortFlow, bounds, distinct, translate, without_cabs, CabFilter
from .fixtures import model

LINE = [[0.1, 0.62], [0.9, 0.62]]
BIKE = Track(39, "motorcycle", (100, 90, 180, 200), 0.59)


class ApproachTests(unittest.TestCase):
    def setUp(self):
        self.flow = ShortFlow(LINE)
        self.texture = np.random.default_rng(133).integers(0, 255, (82, 66, 3), dtype=np.uint8)

    def image(self, i, video="camera", dy=8, blank=False):
        im = np.zeros((260, 280, 3), np.uint8)
        if not blank:
            y = 75 - i * dy
            im[y:y+82, 105:171] = self.texture
        return Frame(video, i, i * 80, im)

    def test_clip_and_return_to_original(self):
        line = [[0.30, 0.65], [0.65, 0.70]]
        self.assertEqual(bounds(line, 1280, 720, "up"), (204, 138, 1012, 720))
        self.assertEqual(bounds(LINE, 1280, 720, "down"), (0, 0, 1280, 720))
        tr = translate(BIKE, 33, 61)
        self.assertEqual(tr.bbox, (133, 151, 213, 261))
        self.assertEqual(tr.track_id, BIKE.track_id)

    def test_model_only_sees_road(self):
        line = [[0.30, 0.65], [0.65, 0.70]]
        m = model([(11, 3, 0.77, [5, 7, 50, 60])])
        cfg = dict(approach_mode=True, stop_line=line, direction="up")
        f = Frame("test", 0, 0, np.zeros((720, 1280, 3), np.uint8))
        with patch("src.detection.detector.load_model", return_value=m):
            actual = Detector(cfg).detect(f)
        self.assertEqual(m.track.call_args.args[0].shape, (582, 808, 3))
        self.assertEqual(actual[0].bbox, (209, 145, 254, 198))

    def test_reject_duplicate_keep_neighbours(self):
        second = Track(42, "motorcycle", (102, 91, 181, 199), 0.84)
        other = Track(45, "motorcycle", (109, 130, 195, 246), 0.51)
        self.assertEqual(distinct([second, other, BIKE]), [BIKE, other])

    def test_short_flow_needs_motion_and_expires(self):
        self.assertFalse(self.flow.update(self.image(0), [], [BIKE]))
        for i in range(1, 5):
            found = self.flow.update(self.image(i), [], [])
            self.assertEqual([t.track_id for t in found], [39])
            self.assertAlmostEqual(found[0].bbox[3], 200 - 8*i, delta=1)
        self.assertFalse(self.flow.update(self.image(5), [], []))

    def test_reject_gap_cut_or_motionless(self):
        for f in (self.image(2), self.image(1, "next"), self.image(1, dy=0),
                  self.image(1, dy=-6), self.image(1, blank=True)):
            self.flow.update(self.image(0), [], [BIKE])
            self.assertFalse(self.flow.update(f, [], []))

    def test_no_weak_seed_or_duplicate(self):
        for seed in [Track(1, "car", BIKE.bbox, 0.7), Track(1, "motorcycle", BIKE.bbox, 0.12)]:
            self.flow.update(self.image(0), [], [seed])
            self.assertFalse(self.flow.update(self.image(1), [], []))
        self.flow.update(self.image(0), [], [BIKE])
        self.assertFalse(self.flow.update(self.image(1), [Track(2, "motorcycle", BIKE.bbox, .86)], []))

    def test_invalid_config(self):
        for cfg in ({"approach_mode": 1}, {"approach_mode": True},
                    {"approach_mode": True, "stop_line": [[.8, .4], [.1, .5]]},
                    {"approach_mode": True, "stop_line": LINE, "direction": "sideways"}):
            with self.assertRaises(ValueError):
                Detector(cfg)

    def test_duplicate_class_on_one_body(self):
        truck = Track(6, "truck", (75, 200, 245, 370), .53)
        bus = Track(8, "bus", (15, 205, 306, 372), .41)
        bike = Track(9, "motorcycle", (110, 250, 162, 373), .55)
        other = Track(11, "car", (260, 201, 405, 370), .75)
        self.assertEqual(distinct([bus, truck, bike, other], True), [truck, bike, other])
        self.assertEqual(distinct([truck, bus]), [truck, bus])

    def test_side_view_truck_cab(self):
        body = Track(6, "truck", (100, 90, 400, 550), 0.69)
        cab = Track(7, "truck", (70, 110, 200, 350), 0.47)
        other = Track(8, "truck", (100, 360, 230, 549), 0.65)
        self.assertEqual(without_cabs([cab, body, BIKE, other]), [body, BIKE, other])

    def test_cab_class_change_and_expiration(self):
        body = Track(6, "truck", (100, 90, 400, 550), 0.69)
        cab = Track(7, "truck", (70, 110, 200, 350), 0.47)
        flipped = Track(7, "motorcycle", (72, 105, 203, 345), 0.31)
        other = Track(7, "motorcycle", (550, 110, 620, 275), 0.74)
        f = CabFilter(2)
        self.assertEqual(f.update(self.image(0), [cab, body]), [body])
        self.assertFalse(f.update(self.image(1), [flipped]))
        self.assertFalse(f.update(self.image(2), [flipped]))
        self.assertEqual(f.update(self.image(3), [flipped]), [flipped])
        f.update(self.image(4), [cab, body])
        self.assertEqual(f.update(self.image(5), [other]), [other])
        f.update(self.image(6), [cab, body])
        self.assertEqual(f.update(self.image(9), [flipped]), [flipped])
