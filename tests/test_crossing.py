import unittest

from crossing import CrossingTracker, StopLine


class CrossingTests(unittest.TestCase):
    def setUp(self) -> None:
        line = StopLine((10, 50), (90, 50), (50, 80), margin=2)
        self.tracker = CrossingTracker(line, max_gap=3)

    def test_only_intersection_inside_segment_counts(self) -> None:
        for track, x in enumerate((9, 10, 90, 91)):
            with self.subTest(x=x):
                self.tracker.observe(track, 1, (x, 60))
                result = self.tracker.observe(track, 2, (x, 40))
                self.assertEqual(result is not None, 10 <= x <= 90)

    def test_jitter_keeps_last_approach_and_counts_once(self) -> None:
        observe = self.tracker.observe
        self.assertIsNone(observe(1, 0, (50, 60)))
        self.assertIsNone(observe(1, 1, (50, 49)))
        before, fraction = observe(1, 2, (50, 45))
        self.assertEqual(before.frame, 0)
        self.assertAlmostEqual(fraction, 2 / 3)
        self.assertIsNone(observe(1, 3, (50, 40)))

    def test_expiry_rejects_only_stale_tracks(self) -> None:
        self.tracker.observe(1, 0, (40, 60))
        self.tracker.observe(2, 1, (60, 60))
        self.tracker.expire(4)
        self.assertIsNone(self.tracker.observe(1, 4, (40, 40)))
        self.assertIsNotNone(self.tracker.observe(2, 4, (60, 40)))

    def test_observe_rejects_stale_pair_without_bulk_cleanup(self) -> None:
        self.tracker.observe(1, 0, (40, 60))
        self.assertIsNone(self.tracker.observe(1, 4, (40, 40)))

    def test_diagonal_endpoint_is_inside(self) -> None:
        line = StopLine((0, 0), (1, 5), (0, 3), 0)
        tracker = CrossingTracker(line, 1)
        tracker.observe(1, 0, (1, 6))
        self.assertIsNotNone(tracker.observe(1, 1, (1, 4)))

    def test_old_observation_does_not_consume_approach(self) -> None:
        observe = self.tracker.observe
        observe(1, 5, (50, 60))
        self.assertIsNone(observe(1, 4, (50, 40)))
        self.assertIsNotNone(observe(1, 6, (50, 40)))

    def test_invalid_line_cannot_disable_crossing_detection(self) -> None:
        for margin in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                StopLine((0, 0), (1, 0), (0, 2), margin)
        with self.assertRaises(ValueError):
            StopLine((0, 0), (1, 0), (0, float("nan")), 0)

    def test_parallel_motion_has_no_intersection(self) -> None:
        from crossing import Sample

        a = Sample(1, (30, 60), 10)
        b = Sample(2, (50, 60), 10)
        self.assertIsNone(self.tracker.stop_line.crossing_fraction(a, b))

    def test_same_side_motion_has_no_intersection(self) -> None:
        from crossing import Sample

        a = Sample(1, (30, 60), 10)
        b = Sample(2, (30, 55), 5)
        self.assertIsNone(self.tracker.stop_line.crossing_fraction(a, b))
