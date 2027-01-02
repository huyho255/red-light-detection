"""Nối quỹ đạo xe máy ngắn hạn khi xe phía sau che bánh."""

import cv2
import numpy as np

from src.contracts import Track


def follow(image, gray, track, occluder_boxes=()):
    # Bám phần trên còn nhìn thấy, tránh vùng bánh dễ bị xe sau che.
    x, y, r, b = track.bbox
    w, h = r - x, b - y
    mask = np.zeros_like(image)
    mask[
        max(0, round(y - 0.28 * h)) : round(y + 0.48 * h),
        round(x + 0.2 * w) : round(r - 0.2 * w),
    ] = 255
    if occluder_boxes:
        base_mask = mask.copy()
        base_pixels = int(np.count_nonzero(base_mask))
        h_img, w_img = mask.shape[:2]
        for ox, oy, or_, ob in occluder_boxes:
            y1 = max(0, round(oy + 0.08 * (ob - oy)))
            y2 = max(y1, min(h_img, round(ob)))
            x1 = max(0, round(ox + 0.1 * (or_ - ox)))
            x2 = max(x1, min(w_img, round(or_ - 0.1 * (or_ - ox))))
            mask[y1:y2, x1:x2] = 0
        if np.count_nonzero(mask) < max(36, int(0.28 * base_pixels)):
            mask = base_mask
    pts = cv2.goodFeaturesToTrack(image, 70, 0.01, 4, mask=mask)
    if pts is None or len(pts) < 12:
        return None
    fwd, ok, _ = cv2.calcOpticalFlowPyrLK(image, gray, pts, None)
    if fwd is None or ok is None:
        return None
    back, rev, _ = cv2.calcOpticalFlowPyrLK(gray, image, fwd, None)
    if back is None or rev is None:
        return None
    good = (ok & rev).ravel().astype(bool) & (
        np.linalg.norm((back - pts)[:, 0], axis=1) < 1.5
    )
    if good.sum() < max(12, len(pts) * 0.4):
        return None
    mat, inliers = cv2.estimateAffinePartial2D(
        pts[good], fwd[good], ransacReprojThreshold=3
    )
    if mat is None or inliers is None or inliers.sum() < max(10, good.sum() * 0.75):
        return None
    if not 0.80 <= mat[0, 0] <= 1.08 or abs(mat[1, 0]) > 0.12:
        return None
    cx, by = mat @ np.array([(x + r) / 2, b, 1])
    if not 1 < b - by < h or abs(cx - (x + r) / 2) > w:
        return None
    bounds = (cx - w * mat[0, 0] / 2, by - h * mat[0, 0], cx + w * mat[0, 0] / 2, by)
    if min(bounds) < 0 or bounds[2] > gray.shape[1] or by > gray.shape[0]:
        return None
    return Track(track.track_id, track.category, tuple(map(float, bounds)), track.score)


class OcclusionBridge:
    def __init__(self):
        self.last = None
        self.last_bikes = {}
        self.history = {}
        self.missing = {}

    def update(self, frame, tracks):
        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        if (
            self.last is None
            or self.last[:2] != (frame.video_id, frame.index - 1)
            or self.last[2].shape != gray.shape
        ):
            self.history.clear()
            self.missing.clear()
            self.last_bikes.clear()
        bikes = {t.track_id: t for t in tracks if t.category == "motorcycle"}
        ids = {t.track_id for t in tracks}
        for key, past in self.history.items():
            if key in ids or len(past) < 4:
                continue
            x, y, r, b = past[-1].bbox
            h, w = b - y, r - x
            if min(w, h) < 30 or past[0].bbox[3] - b < 0.10 * h:
                continue
            # Chỉ xét xe đã di chuyển và có xe khác chồng lên từ phía dưới.
            if any(
                min(r, c) - max(x, a) >= w * 0.20
                and top - 0.10 * h < b < d < b + 1.55 * h
                for a, top, c, d in (t.bbox for t in bikes.values())
            ):
                coexisting_ids = frozenset(self.last_bikes.keys() - {key})
                ref_occluders = [
                    t.bbox for tid, t in self.last_bikes.items() if tid != key
                ]
                self.missing[key] = (
                    frame.index - 1,
                    self.last[2],
                    past[-1],
                    self.last[2],
                    past[-1],
                    coexisting_ids,
                    ref_occluders,
                )
        recovered = []
        for key, (
            idx,
            ref,
            tr,
            prev_g,
            prev_tr,
            coexisting_ids,
            ref_occluders,
        ) in list(self.missing.items()):
            if key in ids or frame.index - idx > 5:
                self.missing.pop(key)
                continue
            found = follow(ref, gray, tr, ref_occluders)
            if found is None and frame.index - idx > 1:
                prev_occluders = [
                    t.bbox for tid, t in self.last_bikes.items() if tid != key
                ]
                found = follow(prev_g, gray, prev_tr, prev_occluders)
            if found is not None:
                x, y, r, b = found.bbox
                # Ưu tiên hộp thật nếu bộ dò đã tìm lại xe với ID khác.
                if not any(
                    abs((a + c - x - r) / 2) < 0.55 * (r - x)
                    and abs(d - b) < 0.38 * (b - y)
                    for a, _, c, d in (
                        t.bbox
                        for t in [
                            *(
                                t
                                for t in bikes.values()
                                if t.track_id not in coexisting_ids
                            ),
                            *recovered,
                        ]
                    )
                ):
                    self.missing[key] = (
                        idx,
                        ref,
                        tr,
                        gray,
                        found,
                        coexisting_ids,
                        ref_occluders,
                    )
                    recovered.append(found)
                    continue
            self.missing.pop(key)
        self.history = {
            k: self.history.get(k, [])[-3:] + [tr] for k, tr in bikes.items()
        }
        self.last = frame.video_id, frame.index, gray
        self.last_bikes = dict(bikes)
        return recovered
