import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.detection.dataset_vn import (
    CLASS_TO_ID,
    _predict_teacher,
    augment_vn_traffic,
    build_vn_dataset,
    is_frame_allowed,
    xyxy_to_yolo,
)
from src.detection.train_vn import train_yolo_vn


class TrainVNTest(unittest.TestCase):
    def test_zero_leakage_blocks_kt_and_eval_windows(self):
        windows = {
            "VN01": [[0, 185]],
            "VN04": [[0, 120], [315, 465]],
        }
        self.assertFalse(is_frame_allowed("KT01", 0, windows))
        self.assertFalse(is_frame_allowed("KT02", 25, windows))
        self.assertFalse(is_frame_allowed("kt01", 10, windows))
        self.assertFalse(is_frame_allowed("kt02", 10, windows))
        self.assertFalse(is_frame_allowed("VN02", -1, windows))
        self.assertFalse(is_frame_allowed("VN01", 0, windows))
        self.assertFalse(is_frame_allowed("VN01", 185, windows))
        self.assertFalse(is_frame_allowed("VN04", 350, windows))

        self.assertTrue(is_frame_allowed("VN04", 200, windows))
        for vid in ("VN02", "VN03", "VN05", "VN06", "VN07"):
            self.assertTrue(is_frame_allowed(vid, 0, windows))
            self.assertTrue(is_frame_allowed(vid, 100, windows))

    def test_xyxy_to_yolo_normalization_and_invalid_boxes(self):
        cx, cy, w, h = xyxy_to_yolo((10, 20, 50, 100), 100, 200)
        self.assertAlmostEqual(cx, 0.3, places=6)
        self.assertAlmostEqual(cy, 0.3, places=6)
        self.assertAlmostEqual(w, 0.4, places=6)
        self.assertAlmostEqual(h, 0.4, places=6)

        cx2, cy2, w2, h2 = xyxy_to_yolo((-10, -5, 120, 100), 100, 200)
        self.assertAlmostEqual(cx2, 0.5, places=6)
        self.assertAlmostEqual(cy2, 0.25, places=6)
        self.assertAlmostEqual(w2, 1.0, places=6)
        self.assertAlmostEqual(h2, 0.5, places=6)

        for bad_box in ((50, 20, 50, 100), (60, 20, 50, 100), (110, 10, 130, 50)):
            with self.assertRaises(ValueError):
                xyxy_to_yolo(bad_box, 100, 200)
        with self.assertRaises(ValueError):
            xyxy_to_yolo((10, 10, 20, 20), 0, 200)
        with self.assertRaises(ValueError):
            xyxy_to_yolo((10, 10, 20, 20), 100, -5)

    def test_yolo_labels_reject_nonfinite_geometry(self) -> None:
        for invalid in (float("nan"), float("inf"), -float("inf")):
            for coordinate in range(4):
                box = [1., 2., 10., 12.]
                box[coordinate] = invalid
                with self.subTest(box=box), self.assertRaises(ValueError):
                    xyxy_to_yolo(box, 20, 20)
            for dimensions in ((invalid, 20), (20, invalid)):
                with self.subTest(size=dimensions), self.assertRaises(ValueError):
                    xyxy_to_yolo([1., 2., 10., 12.], *dimensions)

    def test_teacher_discards_invalid_rows_before_augmentation(self) -> None:
        valid_box = [1.0, 2.0, 12.0, 20.0]
        rows = [
            (valid_box, .8, 1),
            (valid_box, float("nan"), 1),
            (valid_box, 1.1, 1),
            (valid_box, .8, float("nan")),
            (valid_box, .8, 1.5),
            ([0, 2, float("inf"), 20], .8, 1),
            ([float("nan"), 2, 12, 20], .8, 1),
            ([13, 2, 12, 20], .8, 1),
        ]
        boxes, confidence, classes = zip(*rows)
        teacher = Mock()
        predictions = Mock(xyxy=boxes, conf=confidence)
        predictions.cls = classes
        teacher.predict.return_value = [Mock(names=None, boxes=predictions)]
        actual = _predict_teacher(
            teacher, {1: "motorcycle"}, np.zeros((30, 30, 3), np.uint8), .3
        )
        self.assertEqual(actual, [("motorcycle", tuple(valid_box))])
        self.assertEqual(_predict_teacher(
            teacher, {1: "motorcycle"}, np.zeros((30, 30, 3), np.uint8), .9
        ), [])

    def test_augment_vn_traffic_preserves_input_and_dims(self):
        img = np.full((120, 160, 3), 128, dtype=np.uint8)
        original = img.copy()
        dets = [
            ("motorcycle", (30.0, 20.0, 90.0, 100.0)),
            ("car", (100.0, 30.0, 150.0, 90.0)),
        ]
        aug_img, aug_dets = augment_vn_traffic(
            img, dets, rng=np.random.default_rng(7)
        )

        self.assertTrue(np.array_equal(img, original))
        self.assertIsNot(aug_img, img)
        self.assertEqual(aug_img.shape, img.shape)
        self.assertEqual(aug_img.dtype, np.uint8)
        self.assertEqual(aug_dets, dets)
        self.assertIsNot(aug_dets, dets)
        self.assertFalse(np.array_equal(aug_img, img))

    def test_augmentation_preserves_brightness_rounding_and_rng(self) -> None:
        image = np.random.default_rng(19).integers(
            0, 256, size=(48, 64, 3), dtype=np.uint8
        )
        detections = [("car", (5., 6., 24., 32.))]
        for seed in range(16):
            with self.subTest(seed=seed):
                reference_rng = np.random.default_rng(seed)
                alpha = float(reference_rng.uniform(.82, 1.15))
                beta = float(reference_rng.uniform(-10., 10.))
                expected = np.clip(image.astype(np.float32) * alpha + beta,
                                   0., 255.).astype(np.uint8)
                kernel = np.zeros((3, 3), dtype=np.float32)
                if float(reference_rng.random()) < .5:
                    kernel[1, :] = 1.0 / 3.0
                else:
                    kernel[:, 1] = 1.0 / 3.0
                expected = cv2.filter2D(expected, -1, kernel)
                actual_rng = np.random.default_rng(seed)
                actual, labels = augment_vn_traffic(image, detections, actual_rng)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(labels, detections)
                self.assertEqual(actual_rng.random(), reference_rng.random())

    def test_dataset_rebuild_rejects_stale_training_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out_dataset"
            stale = out_dir / "images" / "train" / "VN02_f000002_orig.jpg"
            stale.parent.mkdir(parents=True)
            stale.write_bytes(b"old-image")
            windows_path = root / "windows.json"
            windows_path.write_text("{}", encoding="utf-8")
            (root / "VN02.mp4").touch()
            teacher = Mock(names={0: "car"})
            teacher.predict.return_value = []
            frames = [(idx, np.zeros((16, 16, 3), np.uint8)) for idx in (0, 2)]
            with (
                patch("src.detection.dataset_vn.load_teacher", return_value=teacher) as load,
                patch("src.detection.dataset_vn._extract_allowed_frames", return_value=frames),
                self.assertRaisesRegex(ValueError, "empty directory"),
            ):
                build_vn_dataset(root, out_dir, "teacher.pt", windows_path)
            load.assert_not_called()
            self.assertEqual(stale.read_bytes(), b"old-image")

    def test_dataset_does_not_publish_manifest_when_image_write_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out_dataset"
            (root / "VN02.mp4").touch()
            windows_path = root / "windows.json"
            windows_path.write_text("{}", encoding="utf-8")
            teacher = Mock(names={0: "car"})
            teacher.predict.return_value = []
            frames = [(idx, np.zeros((16, 16, 3), np.uint8)) for idx in (0, 2)]
            with (
                patch("src.detection.dataset_vn.load_teacher", return_value=teacher),
                patch("src.detection.dataset_vn._extract_allowed_frames", return_value=frames),
                patch("src.detection.dataset_vn.cv2.imwrite", return_value=False),
                self.assertRaisesRegex(OSError, "Could not write dataset image"),
            ):
                build_vn_dataset(root, out_dir, "teacher.pt", windows_path)
            self.assertFalse((out_dir / "dataset_manifest.json").exists())
            self.assertFalse((out_dir / "vn_traffic.yaml").exists())
            self.assertFalse(list((out_dir / "labels").rglob("*.txt")))

    def test_colab_dataset_cell_reruns_without_reusing_old_files(self) -> None:
        notebook = Path(__file__).resolve().parents[1] / "train_yolo_colab.ipynb"
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        cell = next("".join(c["source"]) for c in cells
                    if "ds_stats = build_vn_dataset(" in "".join(c["source"]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "VN02.mp4"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (16, 16)
            )
            self.assertTrue(writer.isOpened())
            try:
                for brightness in (40, 100):
                    writer.write(np.full((16, 16, 3), brightness, np.uint8))
            finally:
                writer.release()
            windows = root / "windows.json"
            windows.write_text("{}", encoding="utf-8")
            teacher = Mock(names={0: "car"})
            teacher.predict.return_value = []
            scope = {"Path": Path, "REPO_ROOT": root, "VIDEO_DIR": root, "WINDOWS_PATH": windows}
            with patch("src.detection.dataset_vn.load_teacher", return_value=teacher), patch("builtins.print"):
                exec(compile(cell, str(notebook), "exec"), scope)
                first = Path(scope["ds_stats"]["manifest_path"])
                first_content = first.read_bytes()
                exec(compile(cell, str(notebook), "exec"), scope)
                second = Path(scope["ds_stats"]["manifest_path"])
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_bytes(), first_content)
            self.assertEqual(scope["ds_stats"]["total_images"], 4)
            self.assertEqual(len(list(second.parent.glob("images/*/*.jpg"))), 4)

    def test_build_vn_dataset_with_mock_teacher_and_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_dir = root / "videos"
            out_dir = root / "out_dataset"
            video_dir.mkdir(parents=True, exist_ok=True)

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            for vid in ("VN02", "KT01"):
                writer = cv2.VideoWriter(
                    str(video_dir / f"{vid}.mp4"), fourcc, 10.0, (160, 120)
                )
                self.assertTrue(writer.isOpened())
                for idx in range(6):
                    frame = np.full((120, 160, 3), 40 + idx * 20, dtype=np.uint8)
                    writer.write(frame)
                writer.release()

            windows_path = root / "windows.json"
            windows_path.write_text(
                json.dumps({"VN02": [[0, 1]], "VN01": [[0, 5]]}),
                encoding="utf-8",
            )

            boxes = Mock()
            boxes.xyxy = [
                [10.0, 10.0, 60.0, 80.0],
                [70.0, 20.0, 120.0, 90.0],
                [0.0, 0.0, 20.0, 20.0],
                [30.0, 30.0, 50.0, 50.0],
            ]
            boxes.cls = [2, 1, 0, 1]
            boxes.conf = [0.90, 0.85, 0.95, 0.10]

            teacher = Mock()
            teacher.names = {0: "person", 1: "car", 2: "motorcycle"}
            teacher.predict.return_value = [Mock(names=None, boxes=boxes)]

            with patch(
                "src.detection.dataset_vn.load_teacher", return_value=teacher
            ) as mock_load:
                stats = build_vn_dataset(
                    video_dir=video_dir,
                    out_dir=out_dir,
                    teacher_weights="teacher.pt",
                    windows_path=windows_path,
                    max_frames_per_video=4,
                    conf_thresh=0.28,
                )

            mock_load.assert_called_once_with("teacher.pt")
            self.assertEqual(stats["total_images"], 8)
            self.assertGreaterEqual(stats["train_images"], 1)
            self.assertGreaterEqual(stats["val_images"], 1)
            self.assertEqual(
                stats["train_images"] + stats["val_images"], stats["total_images"]
            )

            yaml_text = Path(stats["yaml_path"]).read_text(encoding="utf-8")
            self.assertIn("train: images/train", yaml_text)
            self.assertIn("val: images/val", yaml_text)
            self.assertIn("0: car", yaml_text)
            self.assertIn("1: motorcycle", yaml_text)
            self.assertIn("2: bus", yaml_text)
            self.assertIn("3: truck", yaml_text)
            self.assertIn(out_dir.resolve().as_posix(), yaml_text)

            manifest = json.loads(
                Path(stats["manifest_path"]).read_text(encoding="utf-8")
            )
            records = manifest["records"]
            self.assertEqual(len(records), 8)
            self.assertTrue(all(r["video_id"] == "VN02" for r in records))
            self.assertTrue(all(r["frame_idx"] >= 2 for r in records))

            label_files = list((out_dir / "labels").rglob("*.txt"))
            self.assertEqual(len(label_files), 8)
            sample_lines = label_files[0].read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(sample_lines), 2)
            class_ids = {int(line.split()[0]) for line in sample_lines}
            self.assertEqual(
                class_ids, {CLASS_TO_ID["motorcycle"], CLASS_TO_ID["car"]}
            )

    def test_train_yolo_vn_calls_ultralytics_with_freeze_and_saves_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_yaml = root / "vn_traffic.yaml"
            data_yaml.write_text("path: .\ntrain: images/train\nval: images/val\n", encoding="utf-8")
            out_weights = root / "weights" / "yolo26n_vn.pt"

            def fake_train(**kwargs):
                save_dir = Path(kwargs["project"]) / kwargs["name"]
                weights_dir = save_dir / "weights"
                weights_dir.mkdir(parents=True, exist_ok=True)
                (weights_dir / "best.pt").write_bytes(b"mock-yolo-weights")
                return Mock(
                    save_dir=str(save_dir),
                    results_dict={"metrics/mAP50(B)": 0.85},
                )

            mock_model = Mock()
            mock_model.train.side_effect = fake_train

            with patch(
                "src.detection.train_vn.create_yolo", return_value=mock_model
            ) as mock_create:
                result = train_yolo_vn(
                    data_yaml=data_yaml,
                    base_weights="yolo26n.pt",
                    out_weights_path=out_weights,
                    epochs=2,
                    imgsz=512,
                    batch=4,
                    device="cpu",
                    freeze=10,
                )

            mock_create.assert_called_once_with("yolo26n.pt")
            mock_model.train.assert_called_once()
            train_kwargs = mock_model.train.call_args.kwargs
            self.assertEqual(train_kwargs["epochs"], 2)
            self.assertEqual(train_kwargs["imgsz"], 512)
            self.assertEqual(train_kwargs["freeze"], 10)
            self.assertEqual(train_kwargs["lr0"], 0.0004)
            self.assertEqual(train_kwargs["workers"], 0)
            self.assertEqual(train_kwargs["device"], "cpu")

            self.assertTrue(out_weights.is_file())
            self.assertEqual(out_weights.read_bytes(), b"mock-yolo-weights")
            self.assertEqual(result["metrics"]["metrics/mAP50(B)"], 0.85)

            metrics_file = out_weights.parent / "training_metrics.json"
            self.assertTrue(metrics_file.is_file())

            with self.assertRaises(ValueError):
                train_yolo_vn(data_yaml, "yolo26n.pt", out_weights, epochs=0)
            with self.assertRaises(ValueError):
                train_yolo_vn(data_yaml, "yolo26n.pt", out_weights, imgsz=500)

    def test_training_never_exports_weights_from_previous_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_yaml = root / "data.yaml"
            data_yaml.write_text("path: .", encoding="utf-8")
            out_weights = root / "model.pt"
            stale = root / "runs" / "vn_finetune" / "weights" / "best.pt"
            stale.parent.mkdir(parents=True)
            stale.write_bytes(b"previous-run")
            model = Mock(trainer=None)
            model.train.return_value = {"metrics/mAP50(B)": 0.7}
            model.save.side_effect = lambda path: Path(path).write_bytes(b"new-run")
            with patch("src.detection.train_vn.create_yolo", return_value=model):
                train_yolo_vn(data_yaml, "base.pt", out_weights)
            self.assertEqual(out_weights.read_bytes(), b"new-run")
            self.assertFalse(model.train.call_args.kwargs["exist_ok"])
            self.assertEqual(stale.read_bytes(), b"previous-run")

    def test_build_vn_dataset_preserves_coco_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_dir = root / "videos"
            out_dir = root / "out_coco"
            video_dir.mkdir(parents=True, exist_ok=True)

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(video_dir / "VN02.mp4"), fourcc, 10.0, (160, 120)
            )
            self.assertTrue(writer.isOpened())
            for _ in range(2):
                writer.write(np.full((120, 160, 3), 80, dtype=np.uint8))
            writer.release()

            windows_path = root / "windows.json"
            windows_path.write_text("{}", encoding="utf-8")

            boxes = Mock()
            boxes.xyxy = [[10.0, 10.0, 60.0, 80.0], [70.0, 20.0, 120.0, 90.0]]
            boxes.cls = [3, 2]
            boxes.conf = [0.90, 0.85]

            teacher = Mock()
            teacher.names = {
                0: "person",
                1: "bicycle",
                2: "car",
                3: "motorcycle",
                4: "airplane",
                5: "bus",
                6: "train",
                7: "truck",
            }
            teacher.predict.return_value = [Mock(names=None, boxes=boxes)]

            with patch("src.detection.dataset_vn.load_teacher", return_value=teacher):
                stats = build_vn_dataset(
                    video_dir=video_dir,
                    out_dir=out_dir,
                    teacher_weights="yolo26s.pt",
                    windows_path=windows_path,
                    max_frames_per_video=2,
                    preserve_coco_ids=True,
                )

            yaml_text = Path(stats["yaml_path"]).read_text(encoding="utf-8")
            records = json.loads(Path(stats["manifest_path"]).read_text(encoding="utf-8"))["records"]
            groups = {
                split: {(row["video_id"], row["frame_idx"]) for row in records if row["split"] == split}
                for split in ("train", "val")
            }
            self.assertTrue(groups["train"])
            self.assertTrue(groups["val"])
            self.assertTrue(groups["train"].isdisjoint(groups["val"]))
            self.assertIn("0: person", yaml_text)
            self.assertIn("2: car", yaml_text)
            self.assertIn("3: motorcycle", yaml_text)
            self.assertIn("5: bus", yaml_text)
            self.assertIn("7: truck", yaml_text)

            label_files = list((out_dir / "labels").rglob("*.txt"))
            self.assertEqual(len(label_files), stats["total_images"])
            class_ids = {
                int(line.split()[0])
                for line in label_files[0].read_text(encoding="utf-8").splitlines()
            }
            self.assertEqual(class_ids, {2, 3})


if __name__ == "__main__":
    unittest.main()
