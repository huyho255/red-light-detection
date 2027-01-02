"""Appearance (HSV) and kinematic re-identification memory for lost vehicle tracks."""

import math
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from src.contracts import Track


def extract_hsv_hist(
    image_bgr: np.ndarray | None,
    bbox: tuple[float, float, float, float],
) -> np.ndarray | None:
    """Extract an L2-normalized 78-D HSV histogram from the central 60% of bbox."""
    if (
        image_bgr is None
        or not isinstance(image_bgr, np.ndarray)
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or image_bgr.size == 0
    ):
        return None
    if len(bbox) != 4 or not all(map(math.isfinite, bbox)):
        return None
    h_img, w_img = image_bgr.shape[:2]
    x1 = max(0.0, min(float(w_img), float(bbox[0])))
    y1 = max(0.0, min(float(h_img), float(bbox[1])))
    x2 = max(0.0, min(float(w_img), float(bbox[2])))
    y2 = max(0.0, min(float(h_img), float(bbox[3])))
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0.0 or bh <= 0.0:
        return None
    # Keep central 60% (drop 20% border on each side) to suppress road surface pixels.
    cx1 = max(0, int(round(x1 + 0.2 * bw)))
    cy1 = max(0, int(round(y1 + 0.2 * bh)))
    cx2 = min(w_img, int(round(x2 - 0.2 * bw)))
    cy2 = min(h_img, int(round(y2 - 0.2 * bh)))
    if cx2 - cx1 < 4 or cy2 - cy1 < 4:
        return None
    crop = image_bgr[cy1:cy2, cx1:cx2]
    if crop.dtype != np.uint8:
        crop = np.clip(crop, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hs_hist = cv2.calcHist([hsv], [0, 1], None, [12, 6], [0, 180, 0, 256]).flatten()
    # Down-weight Value relative to Hue-Saturation so distinct hues at equal brightness do not match.
    v_hist = cv2.calcHist([hsv], [2], None, [6], [0, 256]).flatten() * 0.5
    feat = np.concatenate([hs_hist, v_hist]).astype(np.float32)
    norm = float(np.linalg.norm(feat))
    if norm <= 1e-6:
        return None
    return (feat / norm).astype(np.float32)


def hist_similarity(h1: np.ndarray | None, h2: np.ndarray | None) -> float | None:
    """Return cosine similarity in [0, 1] between two L2-normalized histograms."""
    if h1 is None or h2 is None:
        return None
    return float(np.clip(np.dot(h1, h2), 0.0, 1.0))


def resolve_alias(id_alias: dict[int, int], tid: int) -> int:
    """Resolve an alias chain to its root track_id with cycle guard and path compression."""
    cur = tid
    visited: list[int] = []
    seen: set[int] = set()
    while cur in id_alias and cur not in seen:
        nxt = id_alias[cur]
        if nxt == cur:
            del id_alias[cur]
            break
        seen.add(cur)
        visited.append(cur)
        cur = nxt
    for node in visited:
        if node != cur:
            id_alias[node] = cur
        elif node in id_alias:
            del id_alias[node]
    return cur


class LostTrackMemory:
    """Re-links newly spawned tracker IDs to recently lost confirmed tracks using kinematics and HSV."""

    def __init__(self, max_age: int = 6):
        self.max_age = max_age
        self.reset()

    def reset(self) -> None:
        self.seen_ids: set[int] = set()
        self.active_state: dict[int, dict] = {}
        self.lost_state: dict[int, dict] = {}
        self._last_frame_idx: int | None = None

    def stitch_and_update(
        self,
        frame_idx: int,
        tracks: list[Track],
        width: int,
        height: int,
        id_alias: dict[int, int],
        image_bgr: np.ndarray | None = None,
    ) -> list[Track]:
        if self._last_frame_idx is not None and frame_idx < self._last_frame_idx:
            self.lost_state.clear()
            self.active_state.clear()

        expired = [
            tid
            for tid, st in self.lost_state.items()
            if frame_idx - st["frame_idx"] > self.max_age or frame_idx <= st["frame_idx"]
        ]
        for tid in expired:
            del self.lost_state[tid]

        resolved: list[Track] = []
        for tr in tracks:
            cid = resolve_alias(id_alias, tr.track_id)
            resolved.append(Track(cid, tr.category, tr.bbox, tr.score) if cid != tr.track_id else tr)

        track_hists = [extract_hsv_hist(image_bgr, tr.bbox) for tr in resolved]
        new_indices = [idx for idx, tr in enumerate(resolved) if tr.track_id not in self.seen_ids]
        recovered_prev: dict[int, dict] = {
            tr.track_id: self.lost_state.pop(tr.track_id)
            for tr in resolved if tr.track_id in self.lost_state
        }
        lost_items = [
            (lid, st)
            for lid, st in self.lost_state.items()
            if 1 <= frame_idx - st["frame_idx"] <= self.max_age
        ]

        if lost_items and new_indices:
            candidates_by_category: dict[str, list[tuple[int, int, float, float, float]]] = {}
            for col, tr_idx in enumerate(new_indices):
                tr = resolved[tr_idx]
                left, top, right, bottom = tr.bbox
                candidates_by_category.setdefault(tr.category, []).append(
                    (col, tr_idx, (right - left) * (bottom - top),
                     (left + right) / 2.0, bottom)
                )
            cost = np.full((len(lost_items), len(new_indices)), 100.0, dtype=np.float64)
            for i, (_, st) in enumerate(lost_items):
                dt = frame_idx - st["frame_idx"]
                old_box = st["bbox"]
                old_w = old_box[2] - old_box[0]
                old_h = old_box[3] - old_box[1]
                old_area = max(1.0, old_w * old_h)
                pred_cx = (old_box[0] + old_box[2]) / 2.0 + st["vx"] * dt
                pred_by = old_box[3] + st["vy"] * dt
                x_scale = max(old_w * 1.35, width * 0.06)
                y_scale = max(old_h * 2.1, height * 0.16)
                for j, tr_idx, new_area, new_cx, new_by in candidates_by_category.get(
                    st["category"], ()
                ):
                    if not 0.42 <= new_area / old_area <= 2.35:
                        continue
                    dx = abs(new_cx - pred_cx) / x_scale
                    dy = abs(new_by - pred_by) / y_scale
                    if dx > 0.85 or dy > 1.05:
                        continue
                    sim = hist_similarity(st["hist"], track_hists[tr_idx])
                    if sim is not None:
                        if sim < 0.38:
                            cost[i, j] = 100.0
                            continue
                        cost[i, j] = dx + dy + 0.55 * (1.0 - sim)
                    else:
                        cost[i, j] = dx + dy

            row_ind, col_ind = linear_sum_assignment(cost)
            for ri, cj in zip(row_ind, col_ind):
                if cost[ri, cj] < 1.75:
                    old_id, st = lost_items[ri]
                    tr_idx = new_indices[cj]
                    tr = resolved[tr_idx]
                    root_id = resolve_alias(id_alias, old_id)
                    if tr.track_id != root_id:
                        id_alias[tr.track_id] = root_id
                    resolved[tr_idx] = Track(root_id, tr.category, tr.bbox, tr.score)
                    recovered_prev[root_id] = self.lost_state.pop(old_id)

        by_id: dict[int, Track] = {}
        hist_by_id: dict[int, np.ndarray | None] = {}
        for tr, hist in zip(resolved, track_hists):
            if tr.track_id not in by_id or tr.score > by_id[tr.track_id].score:
                by_id[tr.track_id] = tr
                hist_by_id[tr.track_id] = hist

        present_ids = set(by_id)
        for tid in list(self.active_state):
            if tid not in present_ids:
                self.lost_state[tid] = self.active_state.pop(tid)

        for tid, tr in by_id.items():
            prev = self.active_state.get(tid) or recovered_prev.get(tid)
            new_cx = (tr.bbox[0] + tr.bbox[2]) / 2.0
            new_by = tr.bbox[3]
            new_hist = hist_by_id[tid]
            if prev is not None:
                dt = frame_idx - prev["frame_idx"]
                if dt > 0:
                    old_cx = (prev["bbox"][0] + prev["bbox"][2]) / 2.0
                    old_by = prev["bbox"][3]
                    vx = 0.6 * ((new_cx - old_cx) / dt) + 0.4 * prev["vx"]
                    vy = 0.6 * ((new_by - old_by) / dt) + 0.4 * prev["vy"]
                else:
                    vx, vy = prev["vx"], prev["vy"]
                if prev["hist"] is not None and new_hist is not None:
                    blended = 0.6 * new_hist + 0.4 * prev["hist"]
                    norm = float(np.linalg.norm(blended))
                    hist = (blended / norm).astype(np.float32) if norm > 1e-6 else new_hist
                else:
                    hist = new_hist if new_hist is not None else prev["hist"]
                hits = prev["hits"] + 1
            else:
                vx, vy = 0.0, 0.0
                hist = new_hist
                hits = 1

            self.active_state[tid] = {
                "category": tr.category,
                "bbox": tr.bbox,
                "frame_idx": frame_idx,
                "vx": vx,
                "vy": vy,
                "hist": hist,
                "hits": hits,
            }
            self.seen_ids.add(tid)

        self._last_frame_idx = frame_idx
        return [by_id[k] for k in sorted(by_id)]
