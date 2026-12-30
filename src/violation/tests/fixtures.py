import numpy as np
from src.contracts import Frame, Track

CONFIG = dict(
    light_roi=[0.8, 0.02, 0.95, 0.3], stop_line=[[0.2, 0.5], [0.8, 0.5]], direction="up", margin=0.02
)
RED = (0, 0, 255)
GREEN = (0, 255, 0)


def frame(i=0, color=RED, video="demo"):
    a = np.zeros((100, 100, 3), np.uint8)
    a[2:30, 80:95] = color
    return Frame(video, i, i * 40, a)


def track(b, key=7, x=50):
    return Track(key, "car", (x - 10, b - 15, x + 10, b), 0.9)
