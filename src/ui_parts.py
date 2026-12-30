"""Các thành phần giao diện dùng chung."""

import math
import os
from pathlib import Path

# OpenCV có thể trỏ nhầm Qt 6 sang bộ nạp Qt 5 trên Linux.
for key in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
    if "cv2" in os.environ.get(key, ""):
        del os.environ[key]

from PySide6.QtCore import Qt, Signal, QPointF, QRectF, QUrl
from PySide6.QtGui import QColor, QPainter, QPixmap, QImage, QPen, QDesktopServices, QLinearGradient
from PySide6.QtWidgets import (
    QComboBox,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QSizePolicy,
    QFrame,
    QDialog,
)

COLORS = {"red": "#c93238", "yellow": "#ad6509", "green": "#158357", "unknown": "#626b79"}
NAMES = {"red": "Đèn đỏ", "yellow": "Đèn vàng", "green": "Đèn xanh", "unknown": "Chưa rõ"}
CARS = {"car": "Ô tô", "motorcycle": "Xe máy", "bus": "Xe buýt", "truck": "Xe tải"}
STYLE = """
QWidget {color:#1c2025;background:transparent;font-family:"Segoe UI","Noto Sans";font-size:13px}
QWidget#root,QDialog,QMenu,QComboBox QAbstractItemView {background:white}
QLabel#blue {color:#225987;font-weight:600}
QLabel#tiny {font-size:12px;color:#626972}
QLabel#strong {font-weight:600}
QLineEdit {border:1px solid #d8dadf;border-radius:7px;padding:7px;background:white}
QLineEdit:focus {border-color:#225987}
QLabel#brand {font-size:16px;font-weight:700}
QLabel#title {font-size:25px;font-weight:700;letter-spacing:-.6px}
QLabel#section {font-size:16px;font-weight:650}
QLabel#fine {font-size:12px;color:#626972}
QLabel#metric {font-size:23px;font-weight:700}
QFrame#card {background:#fff;border:1px solid #dedfe2;border-radius:14px}
QFrame#nav {background:#eff0f1;border-radius:11px}
QFrame#rule {background:#e5e6e7}
QPushButton,QComboBox {background:white;border:1px solid #d8dadf;border-radius:8px;
 padding:7px 12px;font-weight:550;min-height:17px}
QComboBox {padding-right:25px}
QComboBox::drop-down {width:0;border:none}
QComboBox QAbstractItemView {border:1px solid #dbdddf;padding:4px;selection-background-color:#e4e8ea;selection-color:#111}
QPushButton:hover,QComboBox:hover {background:#f0f1f3;border-color:#bbb}
QPushButton:disabled {color:#888;background:#f5f5f5}
QPushButton#main {background:#191a1c;border-color:#191a1c;color:white}
QPushButton#main:hover {background:#393b40}
QPushButton#navbtn {background:transparent;color:#626871;border:1px solid transparent;padding:6px 18px}
QPushButton#navbtn:checked {background:white;color:#15171a;border:1px solid #dadcdf;font-weight:650}
QListWidget,QTableWidget {border:0;background:white;outline:0;border-radius:8px}
QListWidget::item {border-bottom:1px solid #eee;border-radius:5px;padding:2px}
QListWidget::item:selected {background:#eef3f6;color:#111}
QListWidget::item:hover {background:#f5f6f7}
QScrollBar:vertical {background:transparent;width:7px}
QScrollBar::handle:vertical {background:#c8cbd0;border-radius:3px;min-height:30px}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0}
QSlider::groove:horizontal {height:5px;background:#e8eaec;border-radius:2px}
QSlider::sub-page:horizontal {background:#222;border-radius:2px}
QSlider::handle:horizontal {background:#16181a;width:13px;margin:-4px 0;border-radius:6px}
QProgressBar {border:none;background:#e5e8ea;border-radius:4px;max-height:8px}
QProgressBar::chunk {background:#287d72;border-radius:4px}
QHeaderView::section {background:#f4f5f6;border:0;height:32px;color:#525860;font-weight:600}
QToolTip {background:#212426;color:#fff;padding:5px}
"""


def label(value="", name=""):
    item = QLabel(value)
    item.setTextFormat(Qt.PlainText)
    item.setObjectName(name)
    return item


def button(value, slot, name=""):
    item = QPushButton(value)
    item.setCursor(Qt.PointingHandCursor)
    item.setObjectName(name)
    item.clicked.connect(slot)
    return item


def box(direction="v", name="", pad=0, gap=10):
    frame = QFrame()
    frame.setObjectName(name)
    layout = QVBoxLayout(frame) if direction == "v" else QHBoxLayout(frame)
    layout.setContentsMargins(pad, pad, pad, pad)
    layout.setSpacing(gap)
    return frame, layout


def row(*items):
    w, h = box("h")
    for item in items:
        if item is None:
            h.addStretch()
        else:
            h.addWidget(item)
    return w


def open_local(path):
    return QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).resolve())))


def pixmap(bgr):
    h, w = bgr.shape[:2]
    return QPixmap.fromImage(QImage(bgr.data, w, h, bgr.strides[0], QImage.Format_BGR888))


class Choice(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor("#545d64"), 1.5))
        x, y = self.width() - 16, self.height() // 2
        p.drawPolyline([QPointF(x - 4, y - 2), QPointF(x, y + 2), QPointF(x + 4, y - 2)])


class Picture(QWidget):
    clicked = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.pm = QPixmap()
        self.rect_img = QRectF()
        self.points = []
        self.setMinimumSize(260, 150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def show_frame(self, frame):
        self.pm = pixmap(frame)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor("#11171c"))
        if self.pm.isNull():
            p.setPen(QColor("white"))
            p.drawText(self.rect(), Qt.AlignCenter, "Chọn video MP4 để xem trước")
            return
        size = self.pm.size().scaled(self.size(), Qt.KeepAspectRatio)
        x, y = (self.width() - size.width()) // 2, (self.height() - size.height()) // 2
        self.rect_img = QRectF(x, y, size.width(), size.height())
        p.drawPixmap(self.rect_img, self.pm, QRectF(self.pm.rect()))
        pts = [QPointF(x + u * size.width(), y + v * size.height()) for u, v in self.points]
        p.setRenderHint(QPainter.Antialiasing)
        for i, point in enumerate(pts):
            p.setPen(QPen(QColor("#39eee1" if i < 2 else "#ffcd41"), 3))
            p.drawEllipse(point, 4, 4)
            if i == 1:
                p.drawLine(pts[0], point)
            if i == 3:
                p.drawRect(QRectF(pts[2], point).normalized())

    def mousePressEvent(self, e):
        r = self.rect_img
        if r.contains(e.position()):
            self.clicked.emit(
                (e.position().x() - r.x()) / r.width(), (e.position().y() - r.y()) / r.height()
            )


class Banner(QFrame):
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        color = QLinearGradient(0, 0, w, h)
        color.setColorAt(0, QColor("#f8f8f8"))
        color.setColorAt(1, QColor("#ebedef"))
        p.setBrush(color)
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(self.rect(), 16, 16)
        p.setPen(QPen(QColor(50, 60, 65, 96), 0.75))
        for j in range(32):
            pts = [
                QPointF(
                    w * (0.61 + 0.39 * t / 100),
                    h
                    * (
                        0.73
                        + 0.20 * math.cos(0.073 * t + 0.062 * j)
                        - 0.006 * j
                        + 0.12 * math.sin(t * 0.032)
                    ),
                )
                for t in range(101)
            ]
            p.drawPolyline(pts)


def show_image(parent, path):
    dlg = QDialog(parent)
    dlg.setWindowTitle("Ảnh bằng chứng  /  " + path.name)
    layout = QVBoxLayout(dlg)
    shot = Picture()
    shot.pm = QPixmap(str(path))
    layout.addWidget(shot)
    layout.addWidget(button("Đóng", dlg.accept))
    dlg.resize(min(1160, parent.width()), min(770, parent.height()))
    dlg.setAttribute(Qt.WA_DeleteOnClose)
    dlg.open()
