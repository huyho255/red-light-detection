import logging

import numpy as np
from src.contracts import Frame, Track
from .tracking import KinematicTrackerBridge, collect, collect_unconfirmed
from .approach import CabFilter, ShortFlow, bounds, distinct, translate
from .constants import VEHICLES
from .occlusion import OcclusionBridge
from .roi_boost import (
    adaptive_preprocess,
    collect_roi_predictions,
    extract_stopline_band,
    merge_roi_detections,
    resolve_weights_path,
)


def load_model(weights):
    from ultralytics import YOLO

    return YOLO(weights)


def _valid_approach_geometry(line, direction) -> bool:
    if direction not in ("up", "down"):
        return False
    if not isinstance(line, (list, tuple)) or len(line) != 2:
        return False
    p0, p1 = line
    if (
        not isinstance(p0, (list, tuple))
        or not isinstance(p1, (list, tuple))
        or len(p0) != 2
        or len(p1) != 2
    ):
        return False
    coords = (p0[0], p0[1], p1[0], p1[1])
    if any(type(v) not in (float, int) or not 0 <= v <= 1 for v in coords):
        return False
    return p0[0] < p1[0]


class Detector:
    def __init__(self, config):
        if not isinstance(config, dict):
            raise TypeError("config must be a dict")
        cfg = config.get("detection", config)
        if not isinstance(cfg, dict):
            raise ValueError("detection must be a configuration object")
        self.weights = cfg.get("weights", "yolo26n.pt")
        self.tracker = cfg.get("tracker", "bytetrack.yaml")
        self.conf = cfg.get("conf", cfg.get("confidence", config.get("confidence", 0.35)))
        self.imgsz = cfg.get("imgsz", 640)
        self.device = cfg.get("device", None)
        self.kinematic_bridge = cfg.get("kinematic_bridge", True)
        self.prefer_finetuned = cfg.get("prefer_finetuned", False)
        self.adaptive_clahe = cfg.get("adaptive_clahe", False)
        self.roi_boost = cfg.get("roi_boost", False)
        self.occlusion_flow = cfg.get("occlusion_flow", False)
        mode = cfg.get("approach_mode", False)
        self.side_view = cfg.get("side_view", False)
        self.merge_classes = cfg.get("merge_classes", False)
        self.hsv_reid = cfg.get("hsv_reid", False)
        lane = config.get("violation", config)
        if not isinstance(lane, dict):
            raise ValueError("violation must be a configuration object")
        self.stop_line = cfg.get("stop_line", lane.get("stop_line", config.get("stop_line")))
        self.line = self.stop_line if mode else None
        self.direction = cfg.get("direction", lane.get("direction", config.get("direction", "up")))
        if not all(isinstance(x, str) and x.strip() for x in (self.weights, self.tracker)):
            raise ValueError("weights and tracker must be non-empty paths")
        if type(self.conf) not in (float, int) or not 0 < self.conf <= 1:
            raise ValueError("conf must be in (0, 1]")
        if type(self.imgsz) is not int or self.imgsz < 32 or self.imgsz % 32:
            raise ValueError("imgsz must be a positive multiple of 32")
        if type(self.kinematic_bridge) is not bool:
            raise ValueError("kinematic_bridge must be boolean")
        for flag_name, flag_val in (
            ("prefer_finetuned", self.prefer_finetuned),
            ("adaptive_clahe", self.adaptive_clahe),
            ("roi_boost", self.roi_boost),
            ("occlusion_flow", self.occlusion_flow),
            ("approach_mode", mode),
            ("side_view", self.side_view),
            ("merge_classes", self.merge_classes),
            ("hsv_reid", self.hsv_reid),
        ):
            if type(flag_val) is not bool:
                raise ValueError(f"{flag_name} must be boolean")
        if mode and not _valid_approach_geometry(self.line, self.direction):
            raise ValueError("invalid approach geometry")
        cuts = lane.get("scene_breaks", [])
        if not isinstance(cuts, list) or any(type(i) is not int or i < 0 for i in cuts):
            raise ValueError("invalid scene_breaks")
        self.scene_breaks = set(cuts)
        self.last_index = -1
        self.model = self.video = None
        self.bridge = KinematicTrackerBridge()
        self.occlusion = OcclusionBridge() if self.occlusion_flow else None
        self.cabs = CabFilter(cfg.get("max_gap", 5)) if self.side_view else None
        self.short_flow = ShortFlow(self.line) if self.line and self.direction == "up" else None
        self.flow_ids = set()

    def detect(self, frame: Frame) -> list[Track]:
        if not isinstance(frame, Frame):
            raise TypeError("expected Frame")
        a = frame.image
        if (
            not isinstance(a, np.ndarray)
            or a.ndim != 3
            or a.shape[2] != 3
            or not a.size
            or a.dtype != np.uint8
        ):
            raise ValueError("expected nonempty H x W x 3 uint8 BGR")
        if any(self.last_index < cut <= frame.index for cut in self.scene_breaks):
            self.video = None
            if self.occlusion_flow:
                self.occlusion = OcclusionBridge()
            if self.cabs is not None:
                self.cabs = CabFilter(self.cabs.hold)
            if self.short_flow is not None:
                self.short_flow = ShortFlow(self.line)
        self.last_index = frame.index
        if self.video != frame.video_id:
            self.video, self.model = frame.video_id, None
            self.bridge.reset()
            self.flow_ids.clear()
        return self.infer(frame)

    def infer(self, frame: Frame) -> list[Track]:
        # Chỉ tải trọng số ở khung đầu tiên của video.
        if self.model is None:
            target_weights = resolve_weights_path(self.weights, self.prefer_finetuned)
            try:
                self.model = load_model(target_weights)
            except Exception as exc:
                raise RuntimeError(f"Cannot load YOLO weights: {target_weights}") from exc
            names = self.model.names
            self.names = names if isinstance(names, dict) else dict(enumerate(names))
            self.classes = [i for i, name in self.names.items() if name in VEHICLES]
            self.bridge.reset()
            if not self.classes:
                logging.getLogger(__name__).warning("YOLO weights contain no supported vehicle labels")
        if not self.classes:
            return []
        self.flow_ids.clear()
        h, w = frame.image.shape[:2]
        left, top, right, bottom = (
            bounds(self.line, w, h, self.direction) if self.line else (0, 0, w, h)
        )
        cw, ch = right - left, bottom - top
        work_img = adaptive_preprocess(frame.image[top:bottom, left:right], self.adaptive_clahe)
        results = self.model.track(
            work_img,
            persist=True,
            conf=self.conf,
            tracker=self.tracker,
            classes=self.classes,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        active = collect(results, self.names, cw, ch, self.conf)
        if self.line:
            active = distinct([translate(tr, left, top) for tr in active], self.merge_classes)
            if self.cabs is not None:
                active = self.cabs.update(frame, active)
            if self.short_flow is not None:
                seeds = collect_unconfirmed(self.model, self.names, cw, ch, self.conf)
                pending = [translate(Track(*row), left, top) for row in seeds]
                extra = self.short_flow.update(frame, active, pending)
                self.flow_ids = {tr.track_id for tr in extra}
                active.extend(extra)
            active.sort(key=lambda t: t.track_id)
            if self.hsv_reid:
                active = self.bridge.memory.stitch_and_update(
                    frame.index, active, w, h, self.bridge.id_alias, image_bgr=frame.image
                )
            return active
        if (
            self.roi_boost
            and self.stop_line is not None
            and callable(getattr(self.model, "predict", None))
        ):
            band = extract_stopline_band(work_img, self.stop_line)
            if band is not None:
                band_img, x_off, y_off = band
                bh, bw = band_img.shape[:2]
                roi_results = self.model.predict(
                    band_img,
                    conf=self.conf,
                    classes=self.classes,
                    imgsz=self.imgsz,
                    device=self.device,
                    verbose=False,
                )
                roi_dets = collect_roi_predictions(
                    roi_results, self.names, bw, bh, x_off, y_off, w, h, self.conf
                )
                active = merge_roi_detections(active, roi_dets)
        if not self.kinematic_bridge:
            return active
        unconfirmed = collect_unconfirmed(self.model, self.names, w, h, self.conf)
        # Giữ ID đã ghép kể cả khi chỉ còn một xe.
        tracks = self.bridge.update(frame.index, active, unconfirmed, w, h, image=frame.image)
        if self.occlusion is not None:
            extra = self.occlusion.update(frame, tracks)
            self.flow_ids = {t.track_id for t in extra}
            tracks.extend(extra)
            tracks.sort(key=lambda t: t.track_id)
        return tracks
