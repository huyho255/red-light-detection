"""Phóng vùng sát vạch và nối ngắn vết xe máy bằng chuyển động ảnh."""

from dataclasses import replace

import cv2
from .occlusion import follow
from .tracking import box_iou


def bounds(line, width, height, direction):
    """Chừa đủ khoảng trống để thấy xe cả trước và sau khi cắt vạch."""
    (x, y), (r, b) = line
    pad = round(height / 4)
    depth = round(height * 11 / 24)
    left, right = max(0, round(x * width) - pad), min(width, round(r * width) + pad)
    top = max(0, round(min(y, b) * height) - depth) if direction == "up" else 0
    bottom = min(height, round(max(y, b) * height) + depth) if direction == "down" else height
    return left, top, right, bottom


def translate(track, dx, dy):
    x, y, r, b = track.bbox
    return replace(track, bbox=(x + dx, y + dy, r + dx, b + dy))


def overlap(tr, items):
    for other in items:
        iou, fraction = box_iou(tr.bbox, other.bbox)
        if iou >= 0.25 or fraction >= 0.55:
            return True
    return False


class ShortFlow:
    """Kiểm chứng hộp xe mới mất dấu bằng các cặp khung liên tiếp."""

    def __init__(self, line):
        self.line = line
        self.last = None
        self.pending = {}

    def near(self, tr, width, height):
        (x, y), (r, b) = self.line
        l, top, right, bottom = tr.bbox
        w, h = right - l, bottom - top
        cx = (l + right) / (2 * width)
        yline = height * (y + (cx - x) * (b - y) / (r - x))
        return (
            tr.category == "motorcycle" and tr.score >= 0.35 and min(w, h) >= 30
            and x - w / (2 * width) <= cx <= r + w / (2 * width)
            and 0 < bottom - yline < min(h, height * 0.20)
        )

    def update(self, frame, active, candidates):
        h, w = frame.image.shape[:2]
        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        if self.last is None or self.last[:3] != (frame.video_id, frame.index - 1, gray.shape):
            self.pending.clear()
        recovered, new = [], {}
        seen = {t.track_id for t in active}
        # Chỉ xuất hộp sau khi kiểm tra LK xuôi/ngược và RANSAC.
        for key, (tr, age) in self.pending.items():
            if key in seen or age >= 4:
                continue
            found = follow(self.last[3], gray, tr)
            if found is None or overlap(found, active + recovered):
                continue
            if tr.bbox[3] - found.bbox[3] < 0.04 * (tr.bbox[3] - tr.bbox[1]):
                continue
            recovered.append(found)
            new[key] = (found, age + 1)
        for tr in sorted(candidates, key=lambda t: -t.score):
            if (tr.track_id not in seen and self.near(tr, w, h)
                    and not overlap(tr, active + [t for t, _ in new.values()])):
                new[tr.track_id] = (tr, 0)
        self.pending = new
        self.last = frame.video_id, frame.index, gray.shape, gray
        return recovered


def distinct(active, merge_classes=False):
    """Ưu tiên vết cũ nếu hai hộp trùng cả diện tích và đáy."""
    kept = []
    for tr in sorted(active, key=lambda t: t.track_id):
        bottom = tr.bbox[3]
        height = bottom - tr.bbox[1]
        for earlier in kept:
            if tr.category != earlier.category:
                # Một thân xe lớn có thể nhận đồng thời nhãn xe tải và xe buýt.
                if not merge_classes or "motorcycle" in (earlier.category, tr.category):
                    continue
                a, y, r, b = earlier.bbox
                l, top, right, _ = tr.bbox
                if (abs((l + right) - (a + r)) > 0.40 * min(right - l, r - a)
                        or min(height, b - y) < 0.7 * max(height, b - y)):
                    continue
            if abs(bottom - earlier.bbox[3]) > 0.12 * min(height, earlier.bbox[3] - earlier.bbox[1]):
                continue
            iou, fraction = box_iou(tr.bbox, earlier.bbox)
            if iou >= 0.67 or fraction >= 0.85:
                break
        else:
            kept.append(tr)
    return kept


def without_cabs(tracks):
    """Góc xiên có thể thấy cả đầu kéo và hộp bao của toàn xe."""
    def is_part(small, large):
        if small == large or large.category != "truck":
            return False
        a, t, c, b = small.bbox
        x, y, r, bottom = large.bbox
        w, h = r - x, bottom - y
        return (
            c - a < 0.65 * w and b - t < 0.75 * h
            and t >= y - 0.05 * h and b < bottom - 0.16 * h
            and box_iou(small.bbox, large.bbox)[1] >= 0.60
        )

    return [tr for tr in tracks if tr.category != "truck"
            or not any(is_part(tr, other) for other in tracks)]


class CabFilter:
    """Giữ nhận định đầu kéo khi cùng ID vừa bị đổi lớp."""

    def __init__(self, max_gap=5):
        self.hold = max_gap
        self.recent = {}
        self.previous = None

    def update(self, frame, tracks):
        if self.previous != (frame.video_id, frame.index - 1):
            self.recent.clear()
        self.previous = frame.video_id, frame.index
        self.recent = {k: v for k, v in self.recent.items() if v[0] >= frame.index}
        kept = without_cabs(tracks)
        for t in tracks:
            if t not in kept:
                self.recent[t.track_id] = (frame.index + self.hold, t.bbox)
        result = []
        for t in kept:
            prior = self.recent.get(t.track_id)
            if prior and box_iou(prior[1], t.bbox)[0] >= 0.25:
                self.recent[t.track_id] = prior[0], t.bbox
                continue
            self.recent.pop(t.track_id, None)
            result.append(t)
        return result
