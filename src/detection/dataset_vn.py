import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CLASS_TO_ID: dict[str, int] = {
    "car": 0,
    "motorcycle": 1,
    "bus": 2,
    "truck": 3,
}
ID_TO_CLASS: dict[int, str] = {idx: name for name, idx in CLASS_TO_ID.items()}
ALLOWED_TRAIN_VIDEOS: tuple[str, ...] = ("VN02", "VN03", "VN05", "VN06", "VN07")


def is_frame_allowed(video_id: str, frame_idx: int, windows: dict) -> bool:
    """Return False for test videos (KT*), negative indices, or any window in windows."""
    if not isinstance(video_id, str) or not video_id.strip():
        return False
    if isinstance(frame_idx, bool) or not isinstance(frame_idx, int) or frame_idx < 0:
        return False

    vid = video_id.strip().upper()
    if vid in {"KT01", "KT02"} or vid.startswith("KT"):
        return False

    if isinstance(windows, dict):
        for key, intervals in windows.items():
            if not isinstance(key, str) or key.strip().upper() != vid:
                continue
            if not isinstance(intervals, (list, tuple)):
                continue
            for span in intervals:
                if not isinstance(span, (list, tuple)) or len(span) < 2:
                    continue
                start, end = int(span[0]), int(span[1])
                if start <= frame_idx <= end:
                    return False
    return True


def xyxy_to_yolo(
    bbox: tuple[float, float, float, float] | list[float],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Clip (x1, y1, x2, y2) to image bounds and convert to normalized YOLO (cx, cy, w, h)."""
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, (int, float))
        or not isinstance(height, (int, float))
        or not math.isfinite(width)
        or not math.isfinite(height)
        or width <= 0
        or height <= 0
    ):
        raise ValueError("Image width and height must be positive.")

    if len(bbox) != 4:
        raise ValueError("bbox must contain 4 coordinates (x1, y1, x2, y2).")

    x1, y1, x2, y2 = (float(v) for v in bbox)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        raise ValueError("bbox coordinates must be finite.")
    w_img = float(width)
    h_img = float(height)

    x1 = max(0.0, min(x1, w_img))
    x2 = max(0.0, min(x2, w_img))
    y1 = max(0.0, min(y1, h_img))
    y2 = max(0.0, min(y2, h_img))

    if x2 <= x1 or y2 <= y1:
        raise ValueError("Degenerate bounding box after clipping.")

    cx = ((x1 + x2) * 0.5) / w_img
    cy = ((y1 + y2) * 0.5) / h_img
    bw = (x2 - x1) / w_img
    bh = (y2 - y1) / h_img
    return (cx, cy, bw, bh)


def augment_vn_traffic(
    image_bgr: np.ndarray,
    detections: list[tuple[str, tuple[float, float, float, float]]],
    rng: Any = None,
) -> tuple[np.ndarray, list[tuple[str, tuple[float, float, float, float]]]]:
    """Augment a Vietnamese traffic frame without modifying the input array or labels."""
    if not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("image_bgr must be a non-empty H x W x 3 BGR ndarray.")

    if rng is None:
        generator = np.random.default_rng()
    elif isinstance(rng, (int, np.integer)):
        generator = np.random.default_rng(int(rng))
    else:
        generator = rng

    out = image_bgr.copy()
    h, w = out.shape[:2]

    # (a) Simulate delivery box / raincoat occluding 25%-35% of motorcycle lower/rear area.
    for cls_name, bbox in detections:
        if cls_name != "motorcycle" or float(generator.random()) >= 0.65:
            continue
        x1, y1, x2, y2 = (float(v) for v in bbox)
        ix1 = max(0, min(w, int(round(x1))))
        iy1 = max(0, min(h, int(round(y1))))
        ix2 = max(0, min(w, int(round(x2))))
        iy2 = max(0, min(h, int(round(y2))))
        bw = ix2 - ix1
        bh = iy2 - iy1
        if bw <= 2 or bh <= 2:
            continue

        occ_frac = float(generator.uniform(0.25, 0.35))
        occ_h = max(2, int(round(bh * occ_frac)))
        occ_w = max(2, int(round(bw * float(generator.uniform(0.55, 0.85)))))
        ry2 = iy2
        ry1 = max(iy1, ry2 - occ_h)
        if float(generator.random()) < 0.5:
            rx1 = ix1
            rx2 = min(ix2, rx1 + occ_w)
        else:
            rx2 = ix2
            rx1 = max(ix1, rx2 - occ_w)

        color = tuple(int(c) for c in generator.integers(25, 220, size=3))
        cv2.rectangle(out, (rx1, ry1), (rx2, ry2), color, thickness=-1)

    # (b) Mild brightness/contrast jitter and 3x3 horizontal/vertical motion blur.
    alpha = float(generator.uniform(0.82, 1.15))
    beta = float(generator.uniform(-10.0, 10.0))
    adjusted = np.multiply(out, alpha, dtype=np.float32)
    adjusted += beta
    np.clip(adjusted, 0.0, 255.0, out=adjusted)
    out = adjusted.astype(np.uint8)

    kernel = np.zeros((3, 3), dtype=np.float32)
    if float(generator.random()) < 0.5:
        kernel[1, :] = 1.0 / 3.0
    else:
        kernel[:, 1] = 1.0 / 3.0
    out = cv2.filter2D(out, -1, kernel)

    return out, list(detections)


def load_teacher(teacher_weights: str | Path):
    """Load a YOLO teacher model for pseudo-labeling."""
    from ultralytics import YOLO

    return YOLO(str(teacher_weights))


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return np.asarray(value.numpy())
    return np.asarray(value)


def _resolve_names(primary: Any, secondary: Any) -> dict[int, str]:
    for source in (primary, secondary):
        if isinstance(source, dict):
            return {int(k): str(v).lower() for k, v in source.items()}
        if isinstance(source, (list, tuple)):
            return {idx: str(name).lower() for idx, name in enumerate(source)}
    return dict(ID_TO_CLASS)


def _predict_teacher(
    teacher: Any,
    teacher_names: dict[int, str],
    frame_bgr: np.ndarray,
    conf_thresh: float,
) -> list[tuple[str, tuple[float, float, float, float]]]:
    results = None
    predict_fn = getattr(teacher, "predict", None)
    if callable(predict_fn):
        candidate = predict_fn(frame_bgr, conf=conf_thresh, verbose=False)
        if isinstance(candidate, (list, tuple)):
            results = candidate
    if results is None:
        candidate = teacher(frame_bgr, conf=conf_thresh, verbose=False)
        if isinstance(candidate, (list, tuple)):
            results = candidate
    if not results:
        return []

    res = results[0]
    names = _resolve_names(getattr(res, "names", None), teacher_names)
    boxes = getattr(res, "boxes", None)
    if boxes is None:
        return []

    xyxy_arr = _to_numpy(getattr(boxes, "xyxy", []))
    conf_arr = _to_numpy(getattr(boxes, "conf", []))
    cls_arr = _to_numpy(getattr(boxes, "cls", []))

    detections: list[tuple[str, tuple[float, float, float, float]]] = []
    for box, conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
        confidence = float(conf)
        class_id = float(cls_id)
        if (
            box.shape != (4,)
            or not np.isfinite(box).all()
            or not conf_thresh <= confidence <= 1.0
            or not math.isfinite(class_id)
            or int(class_id) != class_id
            or box[2] <= box[0]
            or box[3] <= box[1]
        ):
            continue
        cls_name = names.get(int(class_id), "")
        if cls_name in CLASS_TO_ID:
            detections.append(
                (cls_name, (float(box[0]), float(box[1]), float(box[2]), float(box[3])))
            )
    return detections


def _select_evenly(indices: list[int], max_count: int) -> list[int]:
    if max_count <= 0 or not indices:
        return []
    if len(indices) <= max_count:
        return indices
    positions = np.linspace(0, len(indices) - 1, max_count, dtype=int)
    selected: list[int] = []
    seen: set[int] = set()
    for pos in positions:
        idx = indices[int(pos)]
        if idx not in seen:
            seen.add(idx)
            selected.append(idx)
    return selected


def _extract_allowed_frames(
    video_path: Path,
    video_id: str,
    windows: dict,
    max_frames_per_video: int,
) -> list[tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return []

    frames: list[tuple[int, np.ndarray]] = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 0:
            allowed = [
                idx for idx in range(total) if is_frame_allowed(video_id, idx, windows)
            ]
            target_indices = _select_evenly(allowed, max_frames_per_video)
            target_set = set(target_indices)
            if not target_set:
                return []
            max_target = max(target_set)
            for idx in range(max_target + 1):
                if not cap.grab():
                    break
                if idx in target_set:
                    ok, frame_bgr = cap.retrieve()
                    if ok and frame_bgr is not None:
                        frames.append((idx, frame_bgr))
        else:
            idx = 0
            all_allowed: list[tuple[int, np.ndarray]] = []
            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                if is_frame_allowed(video_id, idx, windows):
                    all_allowed.append((idx, frame_bgr))
                idx += 1
            chosen = set(_select_evenly([i for i, _ in all_allowed], max_frames_per_video))
            frames = [(i, img) for i, img in all_allowed if i in chosen]
    finally:
        cap.release()
    return frames


def _write_yolo_labels(
    label_path: Path,
    detections: list[tuple[str, tuple[float, float, float, float]]],
    width: int,
    height: int,
    class_to_id: dict[str, int] = CLASS_TO_ID,
) -> None:
    lines: list[str] = []
    for cls_name, bbox in detections:
        if cls_name not in class_to_id:
            continue
        try:
            cx, cy, bw, bh = xyxy_to_yolo(bbox, width, height)
        except ValueError:
            continue
        lines.append(f"{class_to_id[cls_name]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    label_path.write_text("\n".join(lines), encoding="utf-8")


def build_vn_dataset(
    video_dir: str | Path,
    out_dir: str | Path,
    teacher_weights: str | Path,
    windows_path: str | Path,
    max_frames_per_video: int = 8,
    conf_thresh: float = 0.28,
    preserve_coco_ids: bool = True,
) -> dict[str, Any]:
    """Build an anti-leakage Vietnamese traffic YOLO dataset from allowed calibration videos."""
    if max_frames_per_video < 1:
        raise ValueError("max_frames_per_video must be >= 1.")

    windows_file = Path(windows_path)
    windows: dict = {}
    if windows_file.is_file():
        windows = json.loads(windows_file.read_text(encoding="utf-8"))

    src_dir = Path(video_dir)
    dst_dir = Path(out_dir)
    if dst_dir.exists() and (not dst_dir.is_dir() or any(dst_dir.iterdir())):
        raise ValueError(f"Dataset output must be an empty directory: {dst_dir}")
    for split in ("train", "val"):
        (dst_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    teacher = load_teacher(teacher_weights)
    teacher_names = _resolve_names(getattr(teacher, "names", None), ID_TO_CLASS)
    if (
        preserve_coco_ids
        and len(teacher_names) >= 8
        and set(CLASS_TO_ID).issubset(set(teacher_names.values()))
    ):
        active_class_to_id = {
            name: cid
            for cid, name in sorted(teacher_names.items())
            if name in CLASS_TO_ID
        }
        yaml_names = dict(sorted(teacher_names.items()))
    else:
        active_class_to_id = dict(CLASS_TO_ID)
        yaml_names = dict(ID_TO_CLASS)

    rng = np.random.default_rng(42)

    samples: list[tuple[str, np.ndarray, list[tuple[str, tuple[float, float, float, float]]], str, int]] = []
    for vid in ALLOWED_TRAIN_VIDEOS:
        video_path = src_dir / f"{vid}.mp4"
        if not video_path.is_file():
            continue
        extracted = _extract_allowed_frames(video_path, vid, windows, max_frames_per_video)
        for frame_idx, frame_bgr in extracted:
            if not is_frame_allowed(vid, frame_idx, windows):
                continue
            detections = _predict_teacher(teacher, teacher_names, frame_bgr, conf_thresh)
            stem = f"{vid}_f{frame_idx:06d}"
            samples.append((f"{stem}_orig", frame_bgr, detections, vid, frame_idx))
            aug_img, aug_dets = augment_vn_traffic(frame_bgr, detections, rng=rng)
            samples.append((f"{stem}_aug", aug_img, aug_dets, vid, frame_idx))

    total_images = len(samples)
    source_frames = list(dict.fromkeys((vid, index) for _, _, _, vid, index in samples))
    if len(source_frames) < 2:
        raise ValueError("Need at least two distinct source frames for train and validation.")
    val_count = max(1, round(len(source_frames) * 0.2))
    validation_frames = set(source_frames[-val_count:])

    records: list[dict[str, Any]] = []
    train_images = 0
    val_images = 0
    for stem, img_bgr, dets, vid, frame_idx in samples:
        split = "val" if (vid, frame_idx) in validation_frames else "train"
        if split == "val":
            val_images += 1
        else:
            train_images += 1

        img_path = dst_dir / "images" / split / f"{stem}.jpg"
        lbl_path = dst_dir / "labels" / split / f"{stem}.txt"
        if not cv2.imwrite(str(img_path), img_bgr):
            raise OSError(f"Could not write dataset image: {img_path}")
        h, w = img_bgr.shape[:2]
        _write_yolo_labels(lbl_path, dets, w, h, class_to_id=active_class_to_id)
        records.append({"video_id": vid, "frame_idx": int(frame_idx), "split": split})

    yaml_lines = [
        f"path: {dst_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    for cid, cname in sorted(yaml_names.items()):
        yaml_lines.append(f"  {cid}: {cname}")
    yaml_lines.append("")

    yaml_path = dst_dir / "vn_traffic.yaml"
    yaml_path.write_text("\n".join(yaml_lines), encoding="utf-8")

    manifest_path = dst_dir / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps({"records": records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "total_images": total_images,
        "train_images": train_images,
        "val_images": val_images,
        "yaml_path": str(yaml_path),
        "manifest_path": str(manifest_path),
    }
