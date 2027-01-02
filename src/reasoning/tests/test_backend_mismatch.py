import unittest
from unittest.mock import patch, sentinel

from src.contracts import Crossing, Evidence, Track
from src.reasoning import Reviewer
from src.reasoning.gemma_model import GemmaModel


class BackendMismatchTests(unittest.TestCase):
    def setUp(self) -> None:
        track = Track(1, "car", (1, 1, 5, 5), 0.9)
        crossing = Crossing("clip:1:2", "clip", 2, 40, track, "red")
        self.evidence = Evidence(crossing, ("frame.png",))
        self.reviewer = Reviewer({"use_gemma": True})

    def test_unsupported_model_loading_argument_requests_review(self) -> None:
        with (
            patch(
                "src.reasoning.gemma_model.load_evidence_images", return_value=[]
            ),
            patch.object(
                GemmaModel,
                "_load_backend",
                side_effect=TypeError("unexpected keyword argument 'dtype'"),
            ),
            self.assertLogs("src.reasoning.reviewer", level="WARNING"),
        ):
            decision = self.reviewer.evaluate(self.evidence)
        self.assertEqual(decision.verdict, "review")
        self.assertFalse(decision.used_model)
        self.assertIn("TypeError", decision.reason)

    def test_unsupported_processor_method_requests_review(self) -> None:
        with (
            patch(
                "src.reasoning.gemma_model.load_evidence_images", return_value=[]
            ),
            patch.object(
                GemmaModel, "_load_backend",
                return_value=(sentinel.processor, sentinel.model),
            ),
            patch.object(
                GemmaModel, "_run",
                side_effect=AttributeError("processor has no apply_chat_template"),
            ),
            self.assertLogs("src.reasoning.reviewer", level="WARNING"),
        ):
            decision = self.reviewer.evaluate(self.evidence)
        self.assertEqual(decision.verdict, "review")
        self.assertFalse(decision.used_model)
        self.assertIn("AttributeError", decision.reason)
