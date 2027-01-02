"""Optional fine-tuned weights resolution, adaptive CLAHE, and stop-line ROI boost."""

import math
from pathlib import Path
import cv2
import numpy as np
from src.contracts import Track
from .constants import VEHICLES
from .tracking import box_iou, rows


def resolve_weights_path(
    weights: str,
    prefer_finetuned: bool = False,
    local_weights_dir: Path | None = None,
) -> str:
    """Resolve optional local `<stem>_vn.pt` weights when `prefer_finetuned` is True."""
    if not prefer_finetuned:
        return weights
    weights_dir = (
        Path(local_weights_dir)
        if local_weights_dir is not None
        else Path(__file__).resolve().parent / ".local" / "weights"
    )
    candidate = weights_dir / f"{Path(weights).stem}_vn.pt"
    if candidate.is_file():
        return str(candidate)
    return weights


def adaptive_preprocess(image_bgr: np.ndarray, enabled: bool = False) -> np.ndarray:
    """Return a copied BGR uint8 frame, applying mild LAB CLAHE on dark or glaring frames."""
    if not enabled:
        return image_bgr.copy()
    mean_lum = float(image_bgr.mean())
    if mean_lum < 72.0 or mean_lum > 195.0:
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_chan)
        out = cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
        return np.asarray(out, dtype=np.uint8)
    return image_bgr.copy()


def extract_stopline_band(
    image_bgr: np.ndarray,
    stop_line,
    pad_ratio: float = 0.22,
) -> tuple[np.ndarray, int, int] | None:
    """Crop a horizontal strip around a normalized `[[x0, y0], [x1, y1]]` stop line."""
    if not isinstance(stop_line, (list, tuple)) or len(stop_line) != 2:
        return None
    p0, p1 = stop_line
    if (
        not isinstance(p0, (list, tuple))
        or not isinstance(p1, (list, tuple))
        or len(p0) != 2
        or len(p1) != 2
    ):
        return None
    coords = (p0[0], p0[1], p1[0], p1[1])
    if any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in coords):
        return None
    x0, y0, x1, y1 = map(float, coords)
    if not all(math.isfinite(c) and 0.0 <= c <= 1.0 for c in (x0, y0, x1, y1)):
        return None
    h, w = image_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return None
    min_y, max_y = min(y0, y1), max(y0, y1)
    y0_px = max(0, int(math.floor((min_y - pad_ratio) * h)))
    y1_px = min(h, int(math.ceil((max_y + pad_ratio) * h)))
    band_h = y1_px - y0_px
    if band_h < 32 or band_h >= int(0.88 * h):
        return None
    return (image_bgr[y0_px:y1_px, :].copy(), 0, y0_px)


def collect_roi_predictions(
    results,
    names,
    crop_w: int,
    crop_h: int,
    x_off: int,
    y_off: int,
    full_w: int,
    full_h: int,
    threshold: float,
) -> list[tuple[str, tuple[float, float, float, float], float]]:
    """Collect vehicle detections from `model.predict(...)` on a crop and map to full frame."""
    if not isinstance(names, dict):
        names = dict(enumerate(names))
    detections: list[tuple[str, tuple[float, float, float, float], float]] = []
    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None or boxes.xyxy is None or boxes.cls is None or boxes.conf is None:
            continue
        for rect, cls, score in zip(
            *map(rows, (boxes.xyxy, boxes.cls, boxes.conf)), strict=True
        ):
            if len(rect) != 4:
                continue
            if not all(map(math.isfinite, (*rect, cls, score))):
                continue
            cls_f, score_f = float(cls), float(score)
            if int(cls_f) != cls_f or not threshold <= score_f <= 1.0:
                continue
            label = names.get(int(cls_f))
            if label not in VEHICLES:
                continue
            x1, y1, x2, y2 = map(float, rect)
            x1 = min(float(crop_w), max(0.0, x1)) + float(x_off)
            y1 = min(float(crop_h), max(0.0, y1)) + float(y_off)
            x2 = min(float(crop_w), max(0.0, x2)) + float(x_off)
            y2 = min(float(crop_h), max(0.0, y2)) + float(y_off)
            box = (
                max(0.0, x1),
                max(0.0, y1),
                min(float(full_w), x2),
                min(float(full_h), y2),
            )
            if box[2] > box[0] and box[3] > box[1]:
                detections.append((label, box, score_f))
    return detections


def merge_roi_detections(
    active_tracks: list[Track],
    roi_dets: list[tuple[str, tuple[float, float, float, float], float]],
    iou_thresh: float = 0.35,
) -> list[Track]:
    """Merge non-overlapping stop-line ROI detections into `active_tracks` with temp IDs."""
    merged = list(active_tracks)
    next_id = max([t.track_id for t in merged], default=0) + 1000
    for cat, box, sc in sorted(roi_dets, key=lambda d: d[2], reverse=True):
        if any(
            iou >= iou_thresh or contain >= 0.65
            for iou, contain in (box_iou(box, m.bbox) for m in merged)
        ):
            continue
        merged.append(Track(next_id, cat, box, sc))
        next_id += 1
    return sorted(merged, key=lambda t: t.track_id)
