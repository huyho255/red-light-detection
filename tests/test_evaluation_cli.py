import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate import read_labels, read_predictions

CLI = Path(__file__).resolve().parents[1] / "evaluate.py"
LABEL_HEADER = "video_id,vehicle_id,time_ms,signal,is_positive\n"
PREDICTION_HEADER = "video_id,vehicle_id,time_ms,verdict\n"


class EvaluationCliTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.labels = Path(folder.name) / "labels.csv"
        self.predictions = Path(folder.name) / "predictions.csv"

    def test_command_line_uses_explicit_identity_even_with_quoted_fields(self) -> None:
        self.labels.write_text(
            LABEL_HEADER + '"clip,one",v1,100,red,1\n', encoding="utf-8-sig"
        )
        self.predictions.write_text(
            PREDICTION_HEADER + '"clip,one",v1,105,candidate\n', encoding="utf-8"
        )
        result = subprocess.run(
            [
                sys.executable, str(CLI), "--labels", str(self.labels),
                "--predictions", str(self.predictions), "--tolerance-ms", "5",
            ],
            cwd=self.labels.parent,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual((report["tp"], report["fp"], report["fn"]), (1, 0, 0))
        self.assertEqual(report["timestamp_mae_ms"], 5)

    def test_raw_tracking_csv_without_human_vehicle_identity_is_rejected(self) -> None:
        self.predictions.write_text("video_id,track_id,time_ms,verdict\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing columns: vehicle_id"):
            read_predictions(self.predictions)

    def test_incomplete_duplicate_or_extra_unheaded_values_are_rejected(self) -> None:
        for content, reason in (
            (LABEL_HEADER + "clip,v1,100,red\n", "malformed CSV row"),
            (LABEL_HEADER + "clip,v1,100,red,1,extra\n", "malformed CSV row"),
            (LABEL_HEADER.rstrip() + ",video_id\n", "duplicate CSV header"),
        ):
            with self.subTest(reason=reason):
                self.labels.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, reason):
                    read_labels(self.labels)

    def test_invalid_label_reports_the_record_line(self) -> None:
        self.labels.write_text(LABEL_HEADER + "clip,v1,100,red,unknown\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r":2: is_positive must be 0 or 1"):
            read_labels(self.labels)

    def test_invalid_prediction_is_not_coerced_to_clear(self) -> None:
        self.predictions.write_text(PREDICTION_HEADER + "clip,v1,100,red\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r":2: unsupported prediction verdict"):
            read_predictions(self.predictions)
