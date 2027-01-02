import unittest
from dataclasses import replace
from unittest.mock import Mock

from src.contracts import Crossing, Decision, Evidence, Frame, Track
from src.integration.pipeline import Modules, analyze_frames, review_crossing


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.modules = Modules(Mock(), Mock(), Mock())
        self.frame = Frame("demo", 1, 40, object())
        self.track = Track(7, "car", (1, 1, 5, 8), 0.9)
        self.event = Crossing("demo:7:1", "demo", 1, 40, self.track, "red")
        self.modules.detector.detect.return_value = [self.track]
        self.modules.monitor.observe.return_value = [self.event]

    def test_empty_input(self) -> None:
        self.assertEqual(analyze_frames([], self.modules), [])
        self.modules.detector.detect.assert_not_called()

    def test_no_crossing(self) -> None:
        self.modules.monitor.observe.return_value = []
        self.assertEqual(analyze_frames([self.frame], self.modules), [])
        self.modules.reviewer.evaluate.assert_not_called()

    def test_event_flow(self) -> None:
        decision = Decision(self.event.event_id, "candidate", "red", False)
        self.modules.reviewer.evaluate.return_value = decision
        self.assertEqual(analyze_frames([self.frame], self.modules), [decision])
        self.modules.monitor.observe.assert_called_once_with(self.frame, [self.track])
        self.modules.reviewer.evaluate.assert_called_once_with(Evidence(self.event))

    def test_wrong_event_id(self) -> None:
        self.modules.reviewer.evaluate.return_value = Decision("bad", "clear", "ok", False)
        with self.assertRaises(ValueError):
            analyze_frames([self.frame], self.modules)

    def test_invalid_crossing_id_never_reaches_reviewer(self) -> None:
        event = replace(self.event, event_id="unexpected")
        self.modules.monitor.observe.return_value = [event]
        self.modules.reviewer.evaluate.return_value = Decision(
            event.event_id, "candidate", "red", False
        )
        with self.assertRaisesRegex(ValueError, "event_id"):
            analyze_frames([self.frame], self.modules)
        self.modules.reviewer.evaluate.assert_not_called()

    def test_crossing_without_current_vehicle_never_reaches_reviewer(self) -> None:
        self.modules.detector.detect.return_value = []
        self.modules.reviewer.evaluate.return_value = Decision(
            self.event.event_id, "candidate", "red", False
        )
        with self.assertRaisesRegex(ValueError, "current detection"):
            analyze_frames([self.frame], self.modules)
        self.modules.reviewer.evaluate.assert_not_called()

    def test_stale_crossing_never_reaches_reviewer(self) -> None:
        frame = Frame("next", 1, 40, object())
        self.modules.reviewer.evaluate.return_value = Decision(
            self.event.event_id, "clear", "ok", False
        )
        with self.assertRaisesRegex(ValueError, "frame"):
            analyze_frames([frame], self.modules)
        self.modules.reviewer.evaluate.assert_not_called()

    def test_duplicate_crossing_is_not_reviewed_twice(self) -> None:
        self.modules.monitor.observe.return_value = [self.event, self.event]
        self.modules.reviewer.evaluate.return_value = Decision(
            self.event.event_id, "candidate", "red", False
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            analyze_frames([self.frame], self.modules)
        self.modules.reviewer.evaluate.assert_called_once()

    def test_unsupported_verdict(self) -> None:
        self.modules.reviewer.evaluate.return_value = Decision(
            self.event.event_id, "unknown", "unavailable", False
        )
        with self.assertRaisesRegex(ValueError, "verdict"):
            analyze_frames([self.frame], self.modules)

    def test_review_crossing_passes_ordered_evidence_paths(self) -> None:
        image_paths = ("before.jpg", "crossing.jpg", "after.jpg")
        decision = Decision(self.event.event_id, "candidate", "red", False)
        self.modules.reviewer.evaluate.return_value = decision

        self.assertEqual(
            review_crossing(self.event, self.modules, image_paths),
            decision,
        )
        self.modules.reviewer.evaluate.assert_called_once_with(
            Evidence(self.event, image_paths)
        )
