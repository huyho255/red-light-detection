import csv
import json
import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.contracts import Frame, Track
import src.detection.detector as detector_mod
from src.detection.detector import Detector

REPO_ROOT = Path(__file__).resolve().parents[3]
DETECTION_DIR = REPO_ROOT / "src" / "detection"
WINDOWS_PATH = REPO_ROOT / "data" / "windows.json"
VEHICLE_CATEGORIES = {"car", "motorcycle", "bus", "truck"}
FORBIDDEN_EXTS = {".pt", ".mp4", ".avi", ".zip"}
FORBIDDEN_VIDEOS = {"KT01", "KT02"}


class _FakeTensor:
    def __init__(self, data):
        self._arr = np.asarray(data, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self._arr

    def tolist(self):
        return self._arr.tolist()

    def int(self):
        return _FakeTensor(self._arr.astype(np.int64))

    def float(self):
        return _FakeTensor(self._arr.astype(np.float32))

    @property
    def shape(self):
        return self._arr.shape

    def __len__(self):
        return len(self._arr)

    def __iter__(self):
        return iter(self._arr)

    def __getitem__(self, item):
        return self._arr[item]


def _make_result(rows):
    """rows: list of (track_id, cls_id, conf, [x1, y1, x2, y2])"""
    if not rows:
        boxes = SimpleNamespace(
            id=None,
            cls=_FakeTensor(np.empty((0,), dtype=np.float32)),
            conf=_FakeTensor(np.empty((0,), dtype=np.float32)),
            xyxy=_FakeTensor(np.empty((0, 4), dtype=np.float32)),
        )
    else:
        ids = [r[0] for r in rows]
        clss = [r[1] for r in rows]
        confs = [r[2] for r in rows]
        xyxy = [r[3] for r in rows]
        boxes = SimpleNamespace(
            id=_FakeTensor(ids),
            cls=_FakeTensor(clss),
            conf=_FakeTensor(confs),
            xyxy=_FakeTensor(xyxy),
        )
    return [SimpleNamespace(boxes=boxes)]


def is_leaked_frame(video_id: str, frame_idx: int, windows_dict: dict) -> bool:
    vid = str(video_id).strip().upper()
    if vid in FORBIDDEN_VIDEOS:
        return True
    for key, ranges in windows_dict.items():
        if str(key).strip().upper() == vid:
            for start, end in ranges:
                if int(start) <= int(frame_idx) <= int(end):
                    return True
    return False


def _extract_manifest_records(data):
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("records", "frames", "samples", "items", "data"):
            if isinstance(data.get(key), list):
                return data[key]
    return []


class VerificationGateTests(unittest.TestCase):
    def test_contract_invariants_and_immutability(self):
        h, w = 120, 160
        rng = np.random.default_rng(42)
        img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        orig_bytes = img.tobytes()
        frame = Frame(video_id="VN_GATE_01", index=0, time_ms=0, image=img)

        # Mixed detections: unordered IDs, duplicate ID, person class (0),
        # out-of-bounds boxes, and boundary scores (0.349 < 0.35, 0.35, 1.0).
        rows = [
            (10, 2, 0.90, [10.0, 20.0, 60.0, 80.0]),      # car, valid
            (3, 0, 0.99, [5.0, 5.0, 40.0, 90.0]),         # person -> must drop
            (5, 3, 0.349, [15.0, 15.0, 45.0, 55.0]),      # below conf 0.35 -> must drop
            (2, 5, 0.35, [-10.0, -5.0, 50.0, 70.0]),      # bus, boundary conf, clipped left/top
            (7, 7, 1.0, [120.0, 80.0, 200.0, 150.0]),     # truck, max conf, clipped right/bottom
            (2, 2, 0.85, [30.0, 30.0, 90.0, 90.0]),       # duplicate track_id 2
        ]

        class FakeYOLO:
            names = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
            predictor = None

            def track(self, image, **kwargs):
                # Mutate the passed-in image buffer to verify Detector copied frame.image.
                image[:] = 0
                return _make_result(rows)

        with patch.object(detector_mod, "load_model", return_value=FakeYOLO()):
            det = Detector({})
            tracks = det.detect(frame)

        # frame.image must remain bit-for-bit identical
        self.assertEqual(frame.image.tobytes(), orig_bytes)
        self.assertGreater(len(tracks), 0)

        prev_id = -1
        for tr in tracks:
            self.assertIsInstance(tr, Track)
            self.assertIs(type(tr.track_id), int)
            self.assertGreaterEqual(tr.track_id, 0)
            self.assertGreater(tr.track_id, prev_id)
            prev_id = tr.track_id

            self.assertIn(tr.category, VEHICLE_CATEGORIES)
            self.assertEqual(len(tr.bbox), 4)
            l, t, r, b = tr.bbox
            self.assertTrue(all(math.isfinite(c) for c in (l, t, r, b)))
            self.assertGreaterEqual(l, 0.0)
            self.assertLess(l, r)
            self.assertLessEqual(r, float(w))
            self.assertGreaterEqual(t, 0.0)
            self.assertLess(t, b)
            self.assertLessEqual(b, float(h))
            self.assertGreaterEqual(tr.score, 0.35)
            self.assertLessEqual(tr.score, 1.0)

    def test_no_forbidden_binaries_tracked_in_module(self):
        offenders = []
        for path in DETECTION_DIR.rglob("*"):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(DETECTION_DIR).parts
            if ".local" in rel_parts or "__pycache__" in rel_parts:
                continue
            if path.suffix.lower() in FORBIDDEN_EXTS:
                offenders.append(str(path.relative_to(REPO_ROOT)))
        self.assertEqual(offenders, [], f"Forbidden binary files in src/detection: {offenders}")

    def test_zero_data_leakage_manifest_guard(self):
        if WINDOWS_PATH.is_file():
            with WINDOWS_PATH.open("r", encoding="utf-8") as f:
                windows = json.load(f)
        else:
            windows = {
                "VN01": [[0, 185]],
                "VN04": [[0, 120], [315, 465]],
                "VN08": [[130, 263]],
                "VN09": [[0, 374]],
                "VN10": [[80, 93], [160, 190]],
            }

        # Positive leakage tests
        self.assertTrue(is_leaked_frame("KT01", 0, windows))
        self.assertTrue(is_leaked_frame("KT02", 999, windows))
        self.assertTrue(is_leaked_frame("VN01", 0, windows))
        self.assertTrue(is_leaked_frame("VN01", 185, windows))
        self.assertTrue(is_leaked_frame("VN04", 315, windows))
        self.assertTrue(is_leaked_frame("VN04", 465, windows))
        self.assertTrue(is_leaked_frame("VN10", 85, windows))

        # Negative (clean) tests
        self.assertFalse(is_leaked_frame("VN01", 186, windows))
        self.assertFalse(is_leaked_frame("VN04", 200, windows))
        self.assertFalse(is_leaked_frame("VN10", 120, windows))
        self.assertFalse(is_leaked_frame("TRAIN_01", 50, windows))

        local_dir = DETECTION_DIR / ".local"
        if not local_dir.exists():
            return

        for mf in local_dir.rglob("*"):
            if not mf.is_file():
                continue
            ext = mf.suffix.lower()
            if ext == ".json" and "manifest" in mf.name.lower():
                with mf.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                for rec in _extract_manifest_records(data):
                    if not isinstance(rec, dict):
                        continue
                    vid = rec.get("video_id") or rec.get("video")
                    fidx = rec.get("frame_idx") if "frame_idx" in rec else rec.get("index", rec.get("frame"))
                    if vid is not None and fidx is not None:
                        self.assertFalse(
                            is_leaked_frame(vid, int(fidx), windows),
                            f"Leaked frame in {mf}: {vid}#{fidx}",
                        )
            elif ext == ".csv" and "manifest" in mf.name.lower():
                with mf.open("r", encoding="utf-8", newline="") as f:
                    for row in csv.DictReader(f):
                        vid = row.get("video_id") or row.get("video")
                        fidx = row.get("frame_idx") or row.get("index") or row.get("frame")
                        if vid is not None and fidx is not None:
                            self.assertFalse(
                                is_leaked_frame(vid, int(fidx), windows),
                                f"Leaked frame in {mf}: {vid}#{fidx}",
                            )

    def test_extreme_edge_cases(self):
        h, w = 100, 100
        img = np.zeros((h, w, 3), dtype=np.uint8)

        # Edge detections: 0-pixel clipped at right/bottom/left edge + NaN/Inf coords & score
        edge_rows = [
            (1, 2, 0.90, [100.0, 10.0, 120.0, 50.0]),               # clipped to x1=100, x2=100 -> 0-width
            (2, 2, 0.90, [10.0, 100.0, 50.0, 120.0]),               # clipped to 0-height
            (3, 2, 0.90, [-20.0, 10.0, 0.0, 50.0]),                 # clipped to 0-width at left
            (4, 2, 0.90, [float("nan"), 10.0, 50.0, 50.0]),         # NaN x1
            (5, 2, 0.90, [10.0, float("inf"), 50.0, 50.0]),         # Inf y1
            (6, 2, 0.90, [10.0, 10.0, float("-inf"), 50.0]),        # -Inf x2
            (7, 2, float("nan"), [10.0, 10.0, 50.0, 50.0]),         # NaN score
        ]

        created_models = []

        class StatefulFakeYOLO:
            def __init__(self, rows_to_emit):
                self.names = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
                self.predictor = None
                self._rows = rows_to_emit
                self.calls = 0

            def track(self, image, **kwargs):
                self.calls += 1
                return _make_result(self._rows)

        def fake_load_model(weights):
            idx = len(created_models)
            if idx == 0:
                m = StatefulFakeYOLO(edge_rows)
            else:
                m = StatefulFakeYOLO([(idx * 10, 2, 0.88, [10.0, 10.0, 40.0, 40.0])])
            created_models.append(m)
            return m

        with patch.object(detector_mod, "load_model", side_effect=fake_load_model):
            det = Detector({})
            # Video 1: all degenerate/NaN/Inf boxes must be dropped
            tracks_v1 = det.detect(Frame(video_id="VID_A", index=0, time_ms=0, image=img))
            self.assertEqual(tracks_v1, [])

            # Continuous switch across 3 videos: VID_A -> VID_B -> VID_C
            # Force bridge state population before switching
            det.bridge.id_alias[999] = 1
            tracks_v2 = det.detect(Frame(video_id="VID_B", index=0, time_ms=0, image=img))
            self.assertEqual(len(det.bridge.id_alias), 0)
            self.assertEqual(len(tracks_v2), 1)

            det.bridge.id_alias[888] = 2
            tracks_v3 = det.detect(Frame(video_id="VID_C", index=0, time_ms=0, image=img))
            self.assertEqual(len(det.bridge.id_alias), 0)
            self.assertEqual(len(tracks_v3), 1)

        # Model must have been reloaded freshly on every video switch (3 videos -> 3 loads)
        self.assertEqual(len(created_models), 3)


if __name__ == "__main__":
    unittest.main()
