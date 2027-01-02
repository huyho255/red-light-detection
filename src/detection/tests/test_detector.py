import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock
import numpy as np
from src.contracts import Frame, Track
from src.detection import Detector
from src.detection.roi_boost import adaptive_preprocess, resolve_weights_path
from .fixtures import frame, model


class DetectorTest(unittest.TestCase):
    def test_lazy_replace(self):
        with patch("src.detection.detector.load_model") as load:
            d = Detector({})
            d.infer = Mock(return_value=[])
            f = frame()
            self.assertEqual(d.detect(f), [])
            d.infer.assert_called_once_with(f)
            load.assert_not_called()

    def test_persistence(self):
        m = model([(7, 3, 0.9)])
        with patch("src.detection.detector.load_model", return_value=m) as load:
            d = Detector(dict(weights="a.pt", conf=0.35, tracker="custom.yaml"))
            load.assert_not_called()
            for idx, bottom in enumerate((80, 70, 60, 40, 30, 20)):
                m.track.return_value[0].boxes.xyxy = [[40, bottom - 10, 60, bottom]]
                self.assertEqual(d.detect(frame(idx))[0].bbox[-1], bottom)
            load.assert_called_once_with("a.pt")
            self.assertEqual(m.track.call_count, 6)
            for call in m.track.call_args_list:
                self.assertIs(call.kwargs["persist"], True)
                self.assertEqual(call.kwargs["conf"], 0.35)
                self.assertEqual(call.kwargs["tracker"], "custom.yaml")

    def test_new_video(self):
        with patch(
            "src.detection.detector.load_model", side_effect=[model([(7, 3, 0.9)]), model()]
        ) as load:
            d = Detector({})
            self.assertTrue(d.detect(frame()))
            self.assertFalse(d.detect(frame(video="new")))
            self.assertEqual(load.call_count, 2)

    def test_invalid_image(self):
        for a in [
            None,
            np.zeros((0, 7, 3), np.uint8),
            np.zeros((5, 5, 3)),
            np.zeros((5, 5), np.uint8),
            np.zeros((4, 4, 4), np.uint8),
        ]:
            with self.subTest(image=type(a)), self.assertRaises(ValueError):
                Detector({}).detect(Frame("t", 0, 0, a))

    def test_config(self):
        for cfg in [
            None,
            dict(conf=True),
            dict(conf=-1),
            dict(conf=1.01),
            dict(weights=""),
            dict(tracker=None),
            dict(imgsz=41),
            dict(conf=float("nan")),
        ]:
            with self.subTest(cfg=cfg), self.assertRaises((TypeError, ValueError)):
                Detector(cfg)

    def test_loading_error(self):
        with (
            patch("src.detection.detector.load_model", side_effect=OSError),
            self.assertRaisesRegex(RuntimeError, "weights"),
        ):
            Detector({}).detect(frame())

    def test_frame_preserved(self):
        f = frame()
        m = model()

        def interfere(a, **kwargs):
            a[:] = 1
            return []

        m.track.side_effect = interfere
        with patch("src.detection.detector.load_model", return_value=m):
            Detector({}).detect(f)
        self.assertFalse(f.image.any())

    def test_one_track_keeps_alias(self):
        with patch("src.detection.detector.load_model", return_value=model([(7, 3, 0.9)])):
            detector = Detector({})
            detector.detect(frame(0))
            detector.bridge.id_alias[7] = 5
            self.assertEqual(detector.detect(frame(1))[0].track_id, 5)
            self.assertEqual(detector.detect(frame(0, video="new"))[0].track_id, 7)

    def test_prefer_finetuned_resolves_local_weights_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights_dir = Path(tmp)
            vn_weights = weights_dir / "yolo26s_vn.pt"
            vn_weights.write_bytes(b"pt")

            self.assertEqual(
                resolve_weights_path("models/yolo26s.pt", False, weights_dir),
                "models/yolo26s.pt",
            )
            self.assertEqual(
                resolve_weights_path("models/yolo26s.pt", True, weights_dir),
                str(vn_weights),
            )
            self.assertEqual(
                resolve_weights_path("models/yolo26n.pt", True, weights_dir),
                "models/yolo26n.pt",
            )

        with (
            patch("src.detection.detector.resolve_weights_path", return_value="local_vn.pt") as res,
            patch("src.detection.detector.load_model", return_value=model()) as load,
        ):
            Detector({"weights": "models/yolo26s.pt", "prefer_finetuned": True}).detect(frame())
            res.assert_called_once_with("models/yolo26s.pt", True)
            load.assert_called_once_with("local_vn.pt")

    def test_adaptive_clahe_dark_frame_preserves_original_image(self):
        dark = np.zeros((64, 64, 3), dtype=np.uint8)
        dark[:32, :] = 15
        dark[32:, :] = 40
        orig = dark.copy()

        plain_copy = adaptive_preprocess(dark, enabled=False)
        self.assertIsNot(plain_copy, dark)
        self.assertTrue(np.array_equal(plain_copy, orig))

        enhanced = adaptive_preprocess(dark, enabled=True)
        self.assertIsNot(enhanced, dark)
        self.assertEqual(enhanced.dtype, np.uint8)
        self.assertEqual(enhanced.shape, dark.shape)
        self.assertFalse(np.array_equal(enhanced, orig))
        self.assertTrue(np.array_equal(dark, orig))

        m = model()
        f = Frame("demo", 0, 0, dark)
        with patch("src.detection.detector.load_model", return_value=m):
            Detector({"adaptive_clahe": True}).detect(f)
        self.assertTrue(np.array_equal(f.image, orig))
        self.assertFalse(np.array_equal(m.track.call_args.args[0], orig))

    def test_roi_boost_recovers_missed_stopline_vehicle_without_duplicate(self):
        m = model([(1, 3, 0.9, [10, 35, 30, 55])])
        roi_boxes = Mock()
        roi_boxes.xyxy = [[10, 7, 30, 27], [60, 15, 75, 35]]
        roi_boxes.cls = [3, 5]
        roi_boxes.conf = [0.85, 0.75]
        m.predict.return_value = [Mock(boxes=roi_boxes)]

        stop_line = [[0.1, 0.5], [0.9, 0.5]]
        with patch("src.detection.detector.load_model", return_value=m):
            tracks = Detector({"roi_boost": True, "stop_line": stop_line}).detect(frame(0))

        m.predict.assert_called_once()
        self.assertEqual(m.predict.call_args.args[0].shape, (44, 100, 3))
        self.assertEqual(len(tracks), 2)
        self.assertEqual(tracks[0].track_id, 1)
        self.assertEqual(tracks[0].category, "car")
        self.assertEqual(tracks[1].track_id, 1001)
        self.assertEqual(tracks[1].category, "motorcycle")
        self.assertEqual(tracks[1].bbox, (60.0, 43.0, 75.0, 63.0))
        self.assertEqual(tracks[1].score, 0.75)

    def test_detector_forwards_frame_image_to_bridge(self):
        f = frame(0)
        m = model([(7, 3, 0.9)])
        d = Detector({})
        with (
            patch("src.detection.detector.load_model", return_value=m),
            patch.object(d.bridge, "update", return_value=[]) as bridge_update,
        ):
            d.detect(f)
        bridge_update.assert_called_once()
        self.assertIs(bridge_update.call_args.kwargs["image"], f.image)

    def test_occlusion_flow_sorts_tracks_and_resets_flow_ids(self):
        with self.assertRaises(ValueError):
            Detector({"occlusion_flow": "yes"})

        m = model([(12, 3, 0.9, [40, 25, 60, 40])])
        d = Detector({"occlusion_flow": True})
        extra = [Track(2, "motorcycle", (10.0, 20.0, 25.0, 45.0), 0.7)]
        with (
            patch("src.detection.detector.load_model", return_value=m),
            patch.object(d.occlusion, "update", return_value=extra),
        ):
            tracks = d.detect(frame(0, video="v1"))
        self.assertEqual([t.track_id for t in tracks], [2, 12])
        self.assertEqual(d.flow_ids, {2})

        m2 = model()
        m2.names = {2: "person"}
        with patch("src.detection.detector.load_model", return_value=m2):
            d.detect(frame(0, video="v2"))
        self.assertEqual(d.flow_ids, set())

    def test_approach_mode_sorts_short_flow_and_supports_hsv_reid(self):
        line = [[0.1, 0.5], [0.9, 0.5]]
        m = model([(15, 3, 0.9, [20, 20, 60, 60])])
        cfg = {
            "weights": "models/yolo26s.pt",
            "prefer_finetuned": True,
            "approach_mode": True,
            "stop_line": line,
            "direction": "up",
            "hsv_reid": True,
        }
        d = Detector(cfg)
        extra = [Track(3, "motorcycle", (100.0, 200.0, 140.0, 260.0), 0.72)]
        f = Frame("demo", 0, 0, np.zeros((400, 400, 3), dtype=np.uint8))
        with (
            patch("src.detection.detector.resolve_weights_path", return_value="local_vn.pt") as res,
            patch("src.detection.detector.load_model", return_value=m) as load,
            patch.object(d.short_flow, "update", return_value=extra),
            patch.object(
                d.bridge.memory, "stitch_and_update", wraps=d.bridge.memory.stitch_and_update
            ) as stitch,
        ):
            tracks = d.detect(f)

        res.assert_called_once_with("models/yolo26s.pt", True)
        load.assert_called_once_with("local_vn.pt")
        stitch.assert_called_once()
        self.assertIs(stitch.call_args.kwargs["image_bgr"], f.image)
        self.assertEqual([t.track_id for t in tracks], [3, 15])
        self.assertEqual(d.flow_ids, {3})

    def test_shared_confidence_filters_weak_tracks(self) -> None:
        with patch("src.detection.detector.load_model", return_value=model([(7, 3, 0.6)])):
            self.assertEqual(Detector({"confidence": 0.8}).detect(frame()), [])
        self.assertEqual(Detector({"conf": 0.5, "confidence": 0.8}).conf, 0.5)

    def test_malformed_detector_settings(self) -> None:
        for value in (None, False, []):
            with self.assertRaisesRegex(ValueError, "detection"):
                Detector({"detection": value})

    def test_nested_lane_geometry(self) -> None:
        line = [[0.2, 0.4], [0.9, 0.6]]
        detector = Detector({
            "detection": {"approach_mode": True},
            "violation": {"stop_line": line, "direction": "down"},
        })
        self.assertEqual(detector.line, line)
        self.assertEqual(detector.direction, "down")
        self.assertIsNone(detector.short_flow)

    def test_cut_between_observed_frames_discards_tracker_state(self) -> None:
        detector = Detector({"violation": {"scene_breaks": [3]}, "occlusion_flow": True})
        with patch("src.detection.detector.load_model", side_effect=[model(), model()]) as load:
            detector.detect(frame(1))
            previous = detector.occlusion
            detector.detect(frame(2))
            self.assertIs(detector.occlusion, previous)
            detector.detect(frame(4))
            self.assertIsNot(detector.occlusion, previous)
            self.assertEqual(load.call_count, 2)

    def test_incompatible_weights_do_not_look_like_an_empty_road(self) -> None:
        weights = model()
        weights.names = {0: "person"}
        with patch("src.detection.detector.load_model", return_value=weights):
            detector = Detector({})
            with self.assertLogs("src.detection.detector", level="WARNING") as warnings:
                self.assertEqual(detector.detect(frame()), [])
                self.assertEqual(detector.detect(frame(1)), [])
            self.assertEqual(len(warnings.output), 1)
            self.assertIn("vehicle", warnings.output[0])
