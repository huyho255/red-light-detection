from unittest.mock import Mock
import numpy as np
from src.contracts import Frame

NAMES = {1: "truck", 5: "motorcycle", 3: "car", 7: "bus", 2: "person"}


def frame(i=0, video="demo"):
    return Frame(video, i, i * 40, np.zeros((100, 100, 3), np.uint8))


def model(rows=()):
    mock = Mock()
    mock.names = NAMES
    boxes = Mock()
    boxes.xyxy = [r[3] if len(r) > 3 else [40, 25, 60, 40] for r in rows]
    boxes.id = [r[0] for r in rows]
    boxes.cls = [r[1] for r in rows]
    boxes.conf = [r[2] for r in rows]
    mock.track.return_value = [Mock(boxes=boxes)]
    return mock
