"""Convert live tracker results to strictly validated video-local tracks with kinematic low-FPS bridging."""

import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from src.contracts import Track
from .constants import VEHICLES
from .reid import LostTrackMemory, resolve_alias


def rows(tensor):
    if hasattr(tensor, "cpu"):
        tensor = tensor.cpu()
    return tensor.tolist() if hasattr(tensor, "tolist") else tensor


def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter), inter / min(area_a, area_b)


class KinematicTrackerBridge:
    """Links high-confidence unconfirmed ByteTrack detections across zero-IoU frames on low-FPS cameras
    and suppresses single-frame rider/chassis duplicate split boxes on the same vehicle."""

    def __init__(self):
        self.memory = LostTrackMemory(max_age=6)
        self.reset()

    def reset(self):
        self.prev_unconf = []
        self.id_alias = {}
        self.memory.reset()

    def update(self, frame_idx, active_tracks, unconfirmed_dets, width, height, image=None):
        active_ids = {
            resolve_alias(self.id_alias, tr.track_id) for tr in active_tracks
        }
        self.prev_unconf = [
            p for p in self.prev_unconf
            if 0 < frame_idx - p[3] <= 2
            and resolve_alias(self.id_alias, p[0]) not in active_ids
        ]

        linked_unconf = []
        clean_unconf = []
        for bt_id, cat, bbox, sc in sorted(unconfirmed_dets, key=lambda x: x[3], reverse=True):
            if sc < 0.42 or resolve_alias(self.id_alias, bt_id) in active_ids:
                continue
            if any(
                iou >= 0.28 or containment >= 0.60
                for iou, containment in (box_iou(bbox, t.bbox) for t in active_tracks)
            ):
                continue
            if any(box_iou(bbox, u[2])[0] >= 0.38 for u in clean_unconf):
                continue
            clean_unconf.append((bt_id, cat, bbox, sc))

        if self.prev_unconf and clean_unconf:
            geometry = [
                (cat, (bbox[0] + bbox[2]) / 2, bbox[3],
                 (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                for _, cat, bbox, _ in clean_unconf
            ]
            cost = np.full((len(self.prev_unconf), len(clean_unconf)), 10.0)
            for i, (pid, pcat, pbox, pf, pvx, pvy) in enumerate(self.prev_unconf):
                dt = frame_idx - pf
                px = (pbox[0] + pbox[2]) / 2 + pvx * dt
                py = pbox[3] + pvy * dt
                pw, ph = pbox[2] - pbox[0], pbox[3] - pbox[1]
                old_area = max(1.0, pw * ph)
                x_scale = max(pw * 1.2, width * 0.05)
                y_scale = max(ph * 1.9, height * 0.14)
                for j, (cat, cx, by, area) in enumerate(geometry):
                    if cat != pcat:
                        continue
                    if not 0.45 <= area / old_area <= 2.2:
                        continue
                    dx = abs(cx - px) / x_scale
                    dy = abs(by - py) / y_scale
                    if dx <= 0.80 and dy <= 0.95:
                        cost[i, j] = dx + dy
            used_prev, matched_j, next_prev = set(), set(), []
            for ri, cj in zip(*linear_sum_assignment(cost)):
                if cost[ri, cj] < 1.65:
                    pid, pcat, pbox, pf, pvx, pvy = self.prev_unconf[ri]
                    bt_id, cat, bbox, sc = clean_unconf[cj]
                    root_id = resolve_alias(self.id_alias, pid)
                    dt = frame_idx - pf
                    vx = ((bbox[0] + bbox[2]) / 2 - (pbox[0] + pbox[2]) / 2) / dt
                    vy = (bbox[3] - pbox[3]) / dt
                    if bt_id != root_id:
                        self.id_alias[bt_id] = root_id
                    used_prev.add(ri)
                    matched_j.add(cj)
                    linked_unconf.append(Track(root_id, cat, bbox, sc))
                    next_prev.append((root_id, cat, bbox, frame_idx, vx, vy))
            for i, p in enumerate(self.prev_unconf):
                if i not in used_prev and frame_idx - p[3] < 2:
                    next_prev.append(p)
            for j, (bt_id, cat, bbox, sc) in enumerate(clean_unconf):
                if j not in matched_j:
                    cid = resolve_alias(self.id_alias, bt_id)
                    linked_unconf.append(Track(cid, cat, bbox, sc))
                    next_prev.append((cid, cat, bbox, frame_idx, 0.0, 0.0))
            self.prev_unconf = next_prev
        else:
            next_prev = [p for p in self.prev_unconf if frame_idx - p[3] < 2]
            for bt_id, cat, bbox, sc in clean_unconf:
                cid = resolve_alias(self.id_alias, bt_id)
                linked_unconf.append(Track(cid, cat, bbox, sc))
                next_prev.append((cid, cat, bbox, frame_idx, 0.0, 0.0))
            self.prev_unconf = next_prev

        candidates = []
        for tr in active_tracks:
            cid = resolve_alias(self.id_alias, tr.track_id)
            candidates.append(Track(cid, tr.category, tr.bbox, tr.score))
        candidates.extend(linked_unconf)
        candidates.sort(key=lambda t: t.score, reverse=True)

        kept = []
        for tr in candidates:
            ghost = False
            l1, _, r1, b1 = tr.bbox
            cx1, w1 = (l1 + r1) / 2, r1 - l1
            for k in kept:
                iou, contain = box_iou(tr.bbox, k.bbox)
                if iou >= 0.45 or (contain >= 0.72 and tr.category == k.category):
                    ghost = True
                    break
                if (
                    tr.category == "motorcycle"
                    and k.category == "motorcycle"
                    and tr.score < 0.47
                    and k.score >= tr.score + 0.07
                ):
                    l2, t2, r2, b2 = k.bbox
                    cx2, w2, h2 = (l2 + r2) / 2, r2 - l2, b2 - t2
                    x_ov = max(0.0, min(r1, r2) - max(l1, l2)) / max(1.0, min(w1, w2))
                    if (
                        x_ov >= 0.45
                        and -0.35 * h2 <= (b2 - b1) <= 1.15 * h2
                        and abs(cx1 - cx2) <= max(w1, w2) * 0.65
                    ):
                        ghost = True
                        break
            if not ghost:
                kept.append(tr)

        by_id = {}
        for tr in kept:
            if tr.track_id not in by_id or tr.score > by_id[tr.track_id].score:
                by_id[tr.track_id] = tr
        out = self.memory.stitch_and_update(
            frame_idx,
            [by_id[k] for k in sorted(by_id)],
            width,
            height,
            self.id_alias,
            image_bgr=image,
        )
        self.prev_unconf = [
            (resolve_alias(self.id_alias, p[0]), p[1], p[2], p[3], p[4], p[5])
            for p in self.prev_unconf
        ]
        return out


def collect_unconfirmed(model, names, width, height, threshold):
    predictor = getattr(model, "predictor", None)
    trackers = getattr(predictor, "trackers", None)
    if not isinstance(trackers, (list, tuple)) or not trackers:
        return []
    stracks = getattr(trackers[0], "tracked_stracks", None)
    if not isinstance(stracks, list):
        return []
    if not isinstance(names, dict):
        names = dict(enumerate(names))
    found = []
    for st in stracks:
        if getattr(st, "is_activated", True):
            continue
        key = getattr(st, "track_id", None)
        cls = getattr(st, "cls", None)
        score = getattr(st, "score", None)
        xyxy = getattr(st, "xyxy", None)
        if key is None or cls is None or score is None or xyxy is None:
            continue
        rect = rows(xyxy)
        key, cls, score = float(key), float(cls), float(score)
        if len(rect) != 4 or not all(map(math.isfinite, (*rect, key, cls, score))):
            continue
        if key < 0 or int(key) != key or int(cls) != cls or not threshold <= score <= 1:
            continue
        label = names.get(int(cls))
        if label not in VEHICLES:
            continue
        x1, y1, x2, y2 = map(float, rect)
        box = (max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2))
        if box[2] > box[0] and box[3] > box[1]:
            found.append((int(key), label, box, float(score)))
    return found


def collect(results, names, width, height, threshold):
    best = {}
    if not isinstance(names, dict):
        names = dict(enumerate(names))
    for result in results:
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            continue
        for rect, key, cls, score in zip(
            *map(rows, (boxes.xyxy, boxes.id, boxes.cls, boxes.conf)), strict=True
        ):
            if key is None or len(rect) != 4:
                continue
            if not all(map(math.isfinite, (*rect, key, cls, score))):
                continue
            if key < 0 or int(key) != key or int(cls) != cls or not threshold <= score <= 1:
                continue
            label = names.get(int(cls))
            if label not in VEHICLES or (key in best and best[key].score >= score):
                continue
            x1, y1, x2, y2 = map(float, rect)
            box = (max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2))
            if box[2] > box[0] and box[3] > box[1]:
                best[int(key)] = Track(int(key), label, box, float(score))
    return [best[key] for key in sorted(best)]
