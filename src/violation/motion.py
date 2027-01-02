"""Kiểm tra chuyển động thân xe khi đáy hộp nhảy do che khuất."""

from math import ceil, floor

import cv2
import numpy as np


def sample(image, box):
    a, b, c, d = map(float, box)
    x = max(0, floor(a - 0.45 * (c - a)))
    y = max(0, floor(b - 0.40 * (d - b)))
    crop = image[y : ceil(d + 0.30 * (d - b)), x : ceil(c + 0.45 * (c - a))]
    return x, y, (a, b, c, d), cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)


def contraction(previous, image, box):
    if previous is None:
        return False
    x, y, (a, b, c, d), before = previous
    w, h = c - a, d - b
    bottom, top = float(box[3]), float(box[1])
    jump = d - bottom
    if min(w, h) < 12 or jump <= 0 or bottom - top >= 0.92 * h:
        return False
    now = image[y : y + before.shape[0], x : x + before.shape[1]]
    if now.shape[:2] != before.shape:
        return False
    after = cv2.cvtColor(now, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(before)
    mask[
        round(b - y + 0.06 * h) : round(d - y - 0.25 * h),
        round(a - x + 0.14 * w) : round(c - x - 0.14 * w),
    ] = 255
    pts = cv2.goodFeaturesToTrack(before, 60, 0.015, 4, mask=mask)
    if pts is None or len(pts) < 8:
        return False
    args = dict(winSize=(17, 17), maxLevel=2)
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, pts, None, **args)
    if moved is None or ok is None:
        return False
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None, **args)
    if back is None or back_ok is None:
        return False
    good = (ok[:, 0] > 0) & (back_ok[:, 0] > 0) & (np.linalg.norm(pts[:, 0] - back[:, 0], axis=1) < 1.5)
    if good.sum() < max(8, len(pts) / 2):
        return False
    # Bỏ cú nhảy nếu thân xe dịch dưới 1/4 quãng đường đáy hộp.
    return bool(np.median(pts[good, 0, 1] - moved[good, 0, 1]) < 0.25 * jump)
