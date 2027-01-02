"""Chọn vạch và đèn trực tiếp trên khung hình."""

import json
from pathlib import Path
import cv2
from .calibration_timing import default_gap_frames, last_seek_index
from .ui_parts import Choice, Picture, button, label, row
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QVBoxLayout, QSlider, QCheckBox, QMessageBox, QFileDialog


class Calibrate(QDialog):
    def __init__(self, parent, path):
        super().__init__(parent)
        self.setWindowTitle("T06   /   Hiệu chỉnh camera")
        self.resize(min(parent.width(), 1160), min(parent.height(), 810))
        self.video = path
        self.tuning = {}
        self.capture = cv2.VideoCapture(str(path))
        self.view = Picture()
        self.view.setCursor(Qt.CrossCursor)
        self.view.clicked.connect(self.add)
        self.hint = label("", "section")
        self.direction = Choice()
        self.direction.addItems(["Từ dưới lên", "Từ trên xuống"])
        self.close_up = QCheckBox("Tập trung sát vạch")
        self.close_up.setToolTip("Phóng vùng đường sát vạch để bám xe nhỏ. Chọn vùng đèn đủ rộng nếu camera rung.")
        self.cabs = QCheckBox("Lọc đầu kéo ở góc xiên")
        self.cabs.setToolTip("Dùng khi xe tải thường bị đếm riêng phần đầu và thân xe.")
        self.cabs.setEnabled(False)
        self.close_up.toggled.connect(self.cabs.setEnabled)
        self.vertical = QCheckBox("Đèn dọc đỏ, vàng, xanh")
        self.vertical.setChecked(True)
        self.seek = QSlider(Qt.Horizontal)
        self.seek.setRange(0, last_seek_index(self.capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.seek.valueChanged.connect(self.preview)
        self.run = button("Phân tích video", self.accept, "main")
        self.save = button("Lưu JSON", self.export)
        v = QVBoxLayout(self)
        v.setContentsMargins(22, 20, 22, 20)
        v.addWidget(row(label("Hiệu chỉnh camera", "title"), None, self.close_up, self.vertical, self.direction))
        v.addWidget(row(self.hint, None, self.cabs))
        v.addWidget(self.view, 1)
        v.addWidget(self.seek)
        v.addWidget(
            row(
                button("Lùi một điểm", self.undo),
                button("Chọn lại", self.clear),
                button("Nạp JSON", self.load),
                None,
                self.save,
                self.run,
            )
        )
        self.preview(0)
        self.refresh()

    def preview(self, i):
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = self.capture.read()
        if ok:
            self.view.show_frame(img)

    def add(self, x, y):
        if len(self.view.points) < 4:
            self.view.points.append([round(x, 6), round(y, 6)])
            self.refresh()

    def clear(self):
        self.tuning.clear()
        self.view.points.clear()
        self.refresh()

    def undo(self):
        if self.view.points:
            self.view.points.pop()
        self.refresh()

    def refresh(self):
        pts = self.view.points
        ok = len(pts) == 4
        tip = [
            "1   Chọn đầu trái vạch dừng",
            "2   Chọn đầu phải vạch dừng",
            "3   Chọn một góc của cụm đèn",
            "4   Chọn góc đối diện của cụm đèn",
            "Đã chọn đủ bốn điểm. Kiểm tra hướng xe trước khi chạy.",
        ][len(pts)]
        if len(pts) >= 2 and pts[1][0] <= pts[0][0]:
            ok = False
            tip = "Đầu thứ hai phải nằm bên phải. Hãy chọn lại."
        if ok and any(
            abs(a - b) * dim < 2
            for a, b, dim in zip(pts[2], pts[3], (self.view.pm.width(), self.view.pm.height()))
        ):
            ok = False
            tip = "Vùng đèn quá nhỏ. Hãy chọn lại."
        self.hint.setText(tip)
        self.run.setEnabled(ok)
        self.save.setEnabled(ok)
        self.view.update()

    def config(self):
        pts = self.view.points
        (x, y), (r, b) = pts[2:]
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        cfg = dict(
            weights="models/yolo26s.pt",
            tracker="bytetrack.yaml",
            conf=0.18,
            imgsz=704,
            device="cpu",
            threads=4,
            stop_line=pts[:2],
            direction=("up", "down")[self.direction.currentIndex()],
            light_roi=[min(x, r), min(y, b), max(x, r), max(y, b)],
            margin=0.007,
            max_gap=default_gap_frames(fps),
            pwm_hold=2,
            min_v=76,
            min_s=55,
            min_ratio=0.012,
            vertical_lamps=self.vertical.isChecked(),
            use_gemma=False,
        )
        cfg.update(self.tuning)
        if self.close_up.isChecked():
            side = self.cabs.isChecked()
            cfg.update(approach_mode=True, side_view=side, merge_classes=not side,
                       tracker="configs/approach.yaml", conf=0.07, max_gap=5,
                       imgsz=832 if pts[1][0] - pts[0][0] >= 0.4 else 768)
        return cfg

    def load(self):
        path, _ = QFileDialog.getOpenFileName(self, "Nạp hình học camera", "configs", "JSON (*.json)")
        if path:
            try:
                from .violation import Monitor

                cfg = json.loads(Path(path).read_text(encoding="utf8"))
                Monitor(cfg)
                # Chỉ nạp tham số máy quay, giữ trọng số cục bộ.
                cuts = cfg.get("scene_breaks", [])
                if not isinstance(cuts, list) or not all(type(i) is int and i >= 0 for i in cuts):
                    raise ValueError("invalid scene breaks")
                self.tuning = {
                    k: cfg[k]
                    for k in ("min_s", "min_v", "min_ratio", "margin", "max_gap", "pwm_hold", "scene_breaks")
                    if k in cfg
                }
                self.cabs.setChecked(bool(cfg.get("side_view", False)))
                self.view.points = list(cfg["stop_line"]) + [cfg["light_roi"][:2], cfg["light_roi"][2:]]
                self.direction.setCurrentIndex(int(cfg["direction"] == "down"))
                self.close_up.setChecked(bool(cfg.get("approach_mode", False)))
                self.vertical.setChecked(cfg.get("vertical_lamps", False))
                self.refresh()
            except (KeyError, OSError, ValueError, TypeError):
                QMessageBox.warning(self, "T06", "Kiểm tra lại vạch và vùng đèn trong tệp JSON.")

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Lưu cấu hình", "camera.json", "JSON (*.json)")
        if path:
            try:
                Path(path).write_text(json.dumps(self.config(), indent=2), encoding="utf8")
            except OSError as error:
                QMessageBox.warning(self, "T06", str(error))
