"""Convert capture metadata into safe camera-calibration controls."""

from math import isfinite

DEFAULT_CAPTURE_FPS = 15.0
DEFAULT_GAP_SECONDS = 0.65
MIN_GAP_FRAMES = 2
MAX_SLIDER_INDEX = (1 << 31) - 1


def last_seek_index(frame_count: float) -> int:
    if not isfinite(frame_count) or frame_count < 1:
        return 0
    return min(int(frame_count) - 1, MAX_SLIDER_INDEX)


def default_gap_frames(fps: float) -> int:
    usable_fps = fps if isfinite(fps) and fps > 0 else DEFAULT_CAPTURE_FPS
    return max(MIN_GAP_FRAMES, round(usable_fps * DEFAULT_GAP_SECONDS))
