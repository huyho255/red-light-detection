import unittest
from src.violation import Monitor
from src.contracts import Crossing
from .fixtures import CONFIG, frame, track, GREEN


def run(positions, **changes):
    m = Monitor(dict(CONFIG, **changes))
    return [e for i, b in enumerate(positions) for e in m.observe(frame(i), [track(b)])]


class CrossingTest(unittest.TestCase):
    def test_scene_break_resets_light_and_tracks(self):
        for index in (304, 305):
            monitor = Monitor(dict(CONFIG, scene_breaks=[304], pwm_hold=2))
            monitor.observe(frame(303), [track(70)])
            self.assertEqual(monitor.observe(frame(index, (0, 0, 0)), [track(40)]), [])
            self.assertEqual(monitor.signal, "unknown")

    def test_expired_track_is_counted_once_per_scene(self):
        monitor = Monitor(dict(CONFIG, max_gap=1, scene_breaks=[20]))
        for start, count in [(0, 1), (8, 0), (20, 1)]:
            monitor.observe(frame(start), [track(70)])
            self.assertEqual(len(monitor.observe(frame(start + 1), [track(40)])), count)

    def test_diagonal_margin_uses_perpendicular_distance(self):
        diagonal = [[0.2, 0.2], [0.8, 0.8]]
        self.assertEqual(run([52.3, 47.7], stop_line=diagonal), [])
        self.assertEqual(len(run([55, 45], stop_line=diagonal)), 1)

    def test_camera_flags_require_json_booleans(self):
        for key in ("motion_guard", "vertical_lamps"):
            for value in ("false", "true", 1, 0, None):
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ValueError, key):
                        Monitor({**CONFIG, key: value})
            monitor = Monitor({**CONFIG, key: False})
            self.assertFalse(monitor.guard)
            self.assertFalse(monitor.light.vertical)

    def test_demo(self):
        self.assertEqual(
            run([80, 70, 60, 40, 30, 20]), [Crossing("demo:7:3", "demo", 3, 120, track(40), "red")]
        )

    def test_light_at_confirmation(self):
        m = Monitor(CONFIG)
        m.observe(frame(), [track(70)])
        f = frame(1, GREEN)
        image = f.image.copy()
        self.assertEqual(
            m.observe(f, [track(40)]), [Crossing("demo:7:1", "demo", 1, 40, track(40), "green")]
        )
        self.assertTrue((image == f.image).all())
        self.assertFalse(m.observe(frame(2), [track(30)]))

    def test_no_cross(self):
        for seq in [[70, 70], [80, 50, 70], [60, 51, 49, 50, 51], [30, 60], [40, 30, 20]]:
            self.assertEqual(run(seq), [])

    def test_down(self):
        self.assertEqual(len(run([35, 66], direction="down")), 1)
        self.assertFalse(run([65, 33], direction="down"))

    def test_hysteresis(self):
        self.assertEqual(run([70, 51, 49, 50, 49, 45])[0].index, 5)
        self.assertEqual(len(run([70, 30, 70, 30])), 1)

    def test_numpy_coordinates_use_same_precision_as_python_float(self) -> None:
        import numpy as np
        from src.contracts import Track

        for scalar in (np.float16, np.float32, np.float64):
            with self.subTest(scalar=scalar):
                monitor = Monitor(CONFIG)
                monitor.observe(frame(0), [track(53)])
                edge = Track(7, "car", tuple(map(scalar, (40, 33, 60, 48))), 0.9)
                self.assertEqual(monitor.observe(frame(1), [edge]), [])
                self.assertEqual(monitor.line.states[7].side, 48 / 100 - 0.5)
                self.assertEqual(len(monitor.observe(frame(2), [track(47)])), 1)

    def test_exact_deadband_edges_do_not_confirm(self) -> None:
        for direction, at_start, at_end in [
            ("up", [52, 47], [53, 48]), ("down", [48, 53], [47, 52]),
        ]:
            with self.subTest(direction=direction):
                self.assertEqual(run(at_start, direction=direction), [])
                self.assertEqual(run(at_end, direction=direction), [])
        self.assertEqual(len(run([52.0001, 47.9999])), 1)

    def test_sloped(self):
        self.assertEqual(len(run([75, 55], stop_line=[[0.2, 0.5], [0.8, 0.8]])), 1)

    def test_outside(self):
        m = Monitor(CONFIG)
        m.observe(frame(), [track(55, x=90)])
        self.assertFalse(m.observe(frame(1), [track(20, x=80)]))

    def test_segment_not_endpoint(self):
        m = Monitor(CONFIG)
        m.observe(frame(), [track(60, x=40)])
        self.assertTrue(m.observe(frame(1), [track(40, x=90)]))

    def test_intersection_at_endpoint_is_not_lost_to_roundoff(self) -> None:
        for end_x, is_crossing in ((21, True), (20.9999, False)):
            with self.subTest(end_x=end_x):
                monitor = Monitor(CONFIG)
                monitor.observe(frame(0), [track(80, x=10)])
                self.assertEqual(bool(monitor.observe(frame(1), [track(47, x=end_x)])), is_crossing)

    def test_sloped_endpoints_across_resolutions(self) -> None:
        from itertools import product
        import numpy as np
        from src.contracts import Frame, Track

        sizes = [(640, 480), (1280, 720), (1920, 1080), (1080, 1920), (853, 479)]
        images = {size: np.zeros((size[1], size[0], 3), np.uint8) for size in sizes}
        cases = product(sizes, ((0.3, 0.7), (0.7, 0.3)), (0, 1), (-1, 0, 1), ("up", "down"))
        for size, (start_y, end_y), endpoint, offset, direction in cases:
            width, height = size
            start, end = (0.2, start_y), (0.8, end_y)
            dx, dy = end[0] - start[0], end[1] - start[1]
            x, y = (start, end)[endpoint]
            # Cross exactly at an endpoint, or one horizontal pixel inside or outside it.
            delta_x = offset * (1 if endpoint else -1) / width
            center_x, center_y = x + delta_x, y + dy * delta_x / dx
            distances = (0.15, -0.05) if direction == "up" else (-0.05, 0.15)
            positions = [(center_x - d * dy, center_y + d * dx) for d in distances]
            tracks = [
                Track(7, "car", ((px - 0.05) * width, (py - 0.08) * height,
                                  (px + 0.05) * width, py * height), 0.9)
                for px, py in positions
            ]
            monitor = Monitor(dict(CONFIG, stop_line=[start, end], direction=direction))
            with self.subTest(size=size, endpoint=endpoint, start_y=start_y, offset=offset, direction=direction):
                self.assertEqual(monitor.observe(Frame("v", 0, 0, images[size]), [tracks[0]]), [])
                events = monitor.observe(Frame("v", 1, 40, images[size]), [tracks[1]])
                self.assertEqual(len(events), int(offset <= 0))

    def test_two(self):
        m = Monitor(CONFIG)
        self.assertEqual(m.observe(frame(), []), [])
        m.observe(frame(1), [track(70), track(60, 9)])
        self.assertEqual(
            [e.event_id for e in m.observe(frame(2), [track(40), track(45, 9)])],
            ["demo:7:2", "demo:9:2"],
        )

    def test_gap(self):
        for i in (6, 7):
            m = Monitor(CONFIG)
            m.observe(frame(), [track(70)])
            self.assertEqual(bool(m.observe(frame(i), [track(30)])), i == 6)
        m_long = Monitor(dict(CONFIG, max_gap=8))
        m_long.observe(frame(), [track(70)])
        self.assertTrue(m_long.observe(frame(8), [track(30)]))

    def test_video(self):
        m = Monitor(CONFIG)
        m.observe(frame(2), [track(65)])
        self.assertFalse(m.observe(frame(video="other"), [track(40)]))

    def test_reversed(self):
        m = Monitor(CONFIG)
        m.observe(frame(2), [])
        with self.assertRaises(ValueError):
            m.observe(frame(1), [])

    def test_invalid_tracks(self):
        m = Monitor(CONFIG)
        for tracks in [[track(70), track(30)], [track(101)], [track(5)], [track(50, x=1)]]:
            with self.assertRaises(ValueError):
                m.observe(frame(), tracks)
        self.assertFalse(m.observe(frame(), [track(30)]))

    def test_line(self):
        for line in [[[0, 0], [0, 0]], [[0.5, 0.4], [0.5, 0.8]], [[0.7, 0], [0.3, 0.6]]]:
            with self.assertRaises(ValueError):
                Monitor(dict(CONFIG, stop_line=line))

    def test_shrinking_box_on_stopped_vehicle(self):
        import numpy as np
        from src.contracts import Frame, Track

        image = np.random.default_rng(77).integers(0, 255, (200, 200, 3), dtype=np.uint8)
        m = Monitor(dict(CONFIG, motion_guard=True))
        m.observe(Frame("s", 0, 0, image), [Track(1, "car", (50, 32, 150, 114), 0.8)])
        self.assertEqual(
            m.observe(Frame("s", 1, 40, image), [Track(1, "car", (50, 32, 150, 91), 0.8)]), []
        )

    def test_moving_vehicle_with_shrinking_box(self):
        import numpy as np
        from src.contracts import Frame, Track

        image = np.random.default_rng(78).integers(0, 255, (200, 200, 3), dtype=np.uint8)
        m = Monitor(dict(CONFIG, motion_guard=True))
        m.observe(Frame("s", 0, 0, image), [Track(1, "car", (50, 32, 150, 110), 0.8)])
        nxt = np.roll(image, -8, axis=0)
        self.assertEqual(
            len(m.observe(Frame("s", 1, 40, nxt), [Track(1, "car", (50, 24, 150, 94), 0.8)])), 1
        )

    def test_unsigned_box_moving_down_does_not_invoke_flow(self) -> None:
        from unittest.mock import patch
        import numpy as np
        from src.violation.motion import contraction, sample

        image = frame().image
        previous = sample(image, tuple(map(np.uint8, (10, 10, 60, 60))))
        box = tuple(map(np.uint8, (10, 35, 60, 62)))
        with patch("cv2.goodFeaturesToTrack", return_value=None) as features:
            self.assertFalse(contraction(previous, image, box))
            features.assert_not_called()

    def test_motion_guard_handles_mixed_numeric_box_types(self) -> None:
        import numpy as np
        from src.contracts import Frame, Track

        image = np.zeros((300, 300, 3), dtype=np.uint8)
        for old_box, new_box in [
            ((np.int8(120), 90, 160, 170), (120, 120, 160, 140)),
            ((120, 90, 160, 170), (120, np.int8(120), 160, 140)),
        ]:
            with self.subTest(old_box=old_box, new_box=new_box):
                monitor = Monitor(dict(CONFIG, motion_guard=True))
                monitor.observe(Frame("s", 0, 0, image), [Track(1, "car", old_box, 0.9)])
                events = monitor.observe(Frame("s", 1, 40, image), [Track(1, "car", new_box, 0.9)])
                self.assertEqual(len(events), 1)

    def test_subpixel_motion_crop(self) -> None:
        from src.violation.motion import sample

        for box in [(0.1, 0.1, 0.2, 0.2), (99.8, 99.8, 99.9, 99.9)]:
            x, y, _, crop = sample(frame().image, box)
            self.assertEqual(crop.shape, (1, 1))
            self.assertEqual((x, y), (int(box[0]), int(box[1])))

    def test_gap_does_not_compare_nonconsecutive_motion_samples(self) -> None:
        from unittest.mock import patch

        monitor = Monitor(dict(CONFIG, motion_guard=True))
        monitor.observe(frame(0), [track(56)])
        monitor.observe(frame(1), [])
        with patch("src.violation.monitor.contraction", return_value=True) as check:
            events = monitor.observe(frame(2), [track(42)])
        self.assertEqual(len(events), 1)
        check.assert_not_called()

    def test_unavailable_optical_flow_preserves_crossing(self) -> None:
        from unittest.mock import patch
        import numpy as np
        from src.violation.motion import contraction, sample

        image = frame().image
        previous = sample(image, (10, 10, 50, 60))
        points = np.ones((10, 1, 2), dtype=np.float32)
        with (
            patch("cv2.goodFeaturesToTrack", return_value=points),
            patch("cv2.calcOpticalFlowPyrLK", return_value=(None, None, None)),
        ):
            self.assertFalse(contraction(previous, image, (10, 10, 50, 40)))
