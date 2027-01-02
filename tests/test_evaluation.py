import unittest

from src.evaluation import EventKey, Label, Match, Prediction, evaluate, match_crossings


def key(video: str, vehicle: str, time_ms: int) -> EventKey:
    return EventKey(video, vehicle, time_ms)


def positive(time_ms: int) -> Label:
    return Label(key("video", "vehicle", time_ms), "red", True)


def candidate(time_ms: int) -> Prediction:
    return Prediction(key("video", "vehicle", time_ms), "candidate")


class EvaluationTests(unittest.TestCase):
    def test_no_cross_video_or_cross_vehicle_matches(self) -> None:
        labels = [Label(key("east", "one", 100), "red", True)]
        predictions = [
            Prediction(key("west", "one", 100), "candidate"),
            Prediction(key("east", "two", 100), "candidate"),
        ]
        result = evaluate(labels, predictions, 500)
        self.assertEqual(result.matches, ())
        self.assertEqual((result.tp, result.fp, result.fn), (0, 2, 1))

    def test_complete_pairing_uses_chronological_order_even_with_shuffled_inputs(self) -> None:
        labels = [positive(200), positive(0), positive(100)]
        predictions = [candidate(103), candidate(205), candidate(2)]
        self.assertEqual(
            match_crossings(labels, predictions, 5),
            (Match(0, 1, 5), Match(1, 2, 2), Match(2, 0, 3)),
        )

    def test_incomplete_equal_size_group_still_matches_compatible_rows(self) -> None:
        labels = [positive(0), positive(6)]
        predictions = [candidate(6), candidate(100)]
        self.assertEqual(match_crossings(labels, predictions, 0), (Match(1, 0, 0),))

    def test_disjoint_group_timestamp_ranges_never_match(self) -> None:
        labels = [positive(0), positive(1)]
        predictions = [candidate(3), candidate(4)]
        self.assertEqual(match_crossings(labels, predictions, 1), ())
        self.assertEqual(
            match_crossings([positive(3), positive(4)], [candidate(0), candidate(1)], 1),
            (),
        )

    def test_matching_maximizes_pairs_not_nearest_pair_greedily(self) -> None:
        labels = [positive(0), positive(6)]
        predictions = [candidate(4), candidate(10)]
        self.assertEqual(
            match_crossings(labels, predictions, 4),
            (Match(0, 0, 4), Match(1, 1, 4)),
        )

    def test_nearest_timestamp_including_unsorted_rows(self) -> None:
        labels = [positive(200), positive(100)]
        predictions = [candidate(111), candidate(98), candidate(200)]
        self.assertEqual(
            match_crossings(labels, predictions, 20),
            (Match(0, 2, 0), Match(1, 1, 2)),
        )

    def test_equal_error_tie_is_deterministic_and_independent_of_verdict(self) -> None:
        labels = [positive(100)]
        predictions = [candidate(110), Prediction(key("video", "vehicle", 90), "review")]
        result = evaluate(labels, predictions, 10)
        self.assertEqual(result.matches, (Match(0, 1, 10),))
        self.assertEqual((result.tp, result.fp, result.fn), (0, 1, 1))

    def test_ambiguous_group_breaks_duplicate_timestamp_ties_by_input_order(self) -> None:
        labels = [positive(10), positive(20)]
        predictions = [candidate(9), candidate(9), candidate(19)]
        self.assertEqual(
            match_crossings(labels, predictions, 2),
            (Match(0, 0, 1), Match(1, 2, 1)),
        )

    def test_tolerance_inclusive_and_exact_zero_supported(self) -> None:
        self.assertEqual(match_crossings([positive(0)], [candidate(5)], 4), ())
        self.assertEqual(match_crossings([positive(0)], [candidate(5)], 5), (Match(0, 0, 5),))
        self.assertEqual(match_crossings([positive(0)], [candidate(0)], 0), (Match(0, 0, 0),))

    def test_duplicate_ground_truth_is_invalid_but_duplicate_prediction_counts_fp(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate ground-truth"):
            evaluate([positive(0), positive(0)], [], 0)
        result = evaluate([positive(0)], [candidate(0), candidate(0)], 0)
        self.assertEqual((result.tp, result.fp, result.fn), (1, 1, 0))
        self.assertEqual(result.unmatched_predictions, (1,))

    def test_review_and_unmatched_rows_remain_in_metrics(self) -> None:
        labels = [
            Label(key("a", "x", 100), "red", True),
            Label(key("a", "y", 100), "green", False),
            Label(key("b", "x", 100), "red", True),
            Label(key("a", "z", 100), "red", True),
            Label(key("a", "q", 100), "green", False),
        ]
        predictions = [
            Prediction(key("a", "x", 102), "candidate"),
            Prediction(key("a", "x", 103), "candidate"),
            Prediction(key("a", "y", 95), "candidate"),
            Prediction(key("b", "x", 108), "review"),
            Prediction(key("a", "q", 100), "clear"),
            Prediction(key("c", "z", 100), "review"),
        ]
        result = evaluate(labels, predictions, 10)
        self.assertEqual((result.tp, result.fp, result.fn), (1, 2, 2))
        self.assertAlmostEqual(result.precision, 1 / 3)
        self.assertAlmostEqual(result.recall, 1 / 3)
        self.assertAlmostEqual(result.f1, 1 / 3)
        self.assertEqual(result.review_count, 2)
        self.assertEqual(result.matched_count, 4)
        self.assertAlmostEqual(result.review_rate, 2 / 6)
        self.assertEqual(result.timestamp_mae_ms, 3.75)
        self.assertEqual(result.unmatched_labels, (3,))
        self.assertEqual(result.unmatched_predictions, (1, 5))

    def test_no_events_is_not_perfect_accuracy(self) -> None:
        result = evaluate([], [], 10)
        self.assertEqual((result.tp, result.fp, result.fn), (0, 0, 0))
        self.assertIsNone(result.precision)
        self.assertIsNone(result.recall)
        self.assertIsNone(result.f1)
        self.assertIsNone(result.review_rate)
        self.assertIsNone(result.timestamp_mae_ms)

    def test_all_missed_positive_crossings_count_false_negatives(self) -> None:
        result = evaluate([positive(100)], [], 10)
        self.assertEqual((result.tp, result.fp, result.fn), (0, 0, 1))
        self.assertIsNone(result.precision)
        self.assertEqual(result.recall, 0)
        self.assertEqual(result.f1, 0)

    def test_invalid_domain_values_are_rejected(self) -> None:
        for time in (-1, True, 1.5):
            with self.subTest(time=time), self.assertRaises(ValueError):
                key("v", "x", time)
        with self.assertRaises(ValueError):
            key("v", " ", 0)
        with self.assertRaises(ValueError):
            Label(key("v", "x", 0), "off", False)
        with self.assertRaises(ValueError):
            Label(key("v", "x", 0), "red", 1)
        with self.assertRaisesRegex(ValueError, "red signal"):
            Label(key("v", "x", 0), "green", True)
        with self.assertRaises(ValueError):
            Prediction(key("v", "x", 0), "red")
        for tolerance in (-1, True, 1.5):
            with self.subTest(tolerance=tolerance), self.assertRaises(ValueError):
                evaluate([], [], tolerance)
