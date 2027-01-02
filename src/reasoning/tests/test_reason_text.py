import unittest
from unittest.mock import patch

from src.contracts import Crossing, Evidence, Track
from src.reasoning import Reviewer


class ReasonTextTests(unittest.TestCase):
    def setUp(self) -> None:
        track = Track(1, "car", (1, 1, 5, 5), 0.9)
        crossing = Crossing("clip:1:2", "clip", 2, 40, track, "red")
        self.evidence = Evidence(crossing)
        self.reviewer = Reviewer({"use_gemma": True})

    def test_unpaired_surrogate_in_model_reply_falls_back(self) -> None:
        with patch.object(self.reviewer, "_get_model") as get_model:
            get_model.return_value.generate.return_value = (
                r'{"context":"none","reason":"invalid \udc80"}'
            )
            with self.assertLogs("src.reasoning.reviewer", level="WARNING"):
                decision = self.reviewer.evaluate(self.evidence)
        self.assertEqual(decision.verdict, "review")
        self.assertFalse(decision.used_model)
        self.assertIn("valid Unicode", decision.reason)
        decision.reason.encode("utf-8")

    def test_undecodable_path_in_fallback_is_safe_for_utf8_csv(self) -> None:
        with patch.object(self.reviewer, "_get_model") as get_model:
            get_model.return_value.generate.side_effect = OSError("bad path \udc80")
            with self.assertLogs("src.reasoning.reviewer", level="WARNING"):
                decision = self.reviewer.evaluate(self.evidence)
        self.assertEqual(decision.verdict, "review")
        self.assertIn(rb"\udc80", decision.reason.encode("utf-8"))

    def test_nul_character_in_model_reply_falls_back(self) -> None:
        with patch.object(self.reviewer, "_get_model") as get_model:
            get_model.return_value.generate.return_value = (
                r'{"context":"none","reason":"important\u0000context"}'
            )
            with self.assertLogs("src.reasoning.reviewer", level="WARNING"):
                decision = self.reviewer.evaluate(self.evidence)
        self.assertEqual(decision.verdict, "review")
        self.assertFalse(decision.used_model)
        self.assertIn("NUL", decision.reason)
        self.assertNotIn("\x00", decision.reason)

    def test_nul_character_in_model_error_preserves_remaining_text(self) -> None:
        with patch.object(self.reviewer, "_get_model") as get_model:
            get_model.return_value.generate.side_effect = OSError("file\x00missing")
            with self.assertLogs("src.reasoning.reviewer", level="WARNING"):
                decision = self.reviewer.evaluate(self.evidence)
        self.assertEqual(decision.verdict, "review")
        self.assertNotIn("\x00", decision.reason)
        self.assertIn(r"file\x00missing", decision.reason)
