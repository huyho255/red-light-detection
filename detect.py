"""Analyze a local road video using YOLO tracking and Gemma 4 vision."""

import argparse
from dataclasses import dataclass
import json
from decimal import Decimal
from math import ceil, floor, isfinite
from pathlib import Path
import sys

from crossing import CrossingTracker, Point, StopLine
from gemma import ollama_chat_url, read_signal

VEHICLES = {"car", "motorcycle", "bus", "truck"}


def _camera_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate camera configuration key")
    return fields


def coordinates(value: object, count: int, name: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != count or any(
        type(item) not in (int, float) or not 0 <= item <= 1 for item in value
    ):
        raise ValueError(f"{name} needs {count} coordinates between 0 and 1")
    return tuple(value)


@dataclass(frozen=True)
class Camera:
    start: Point
    end: Point
    approach: Point
    signal: tuple[float, float, float, float]
    margin: float
    max_gap_seconds: float

    @classmethod
    def load(cls, path: Path) -> "Camera":
        data = json.loads(
            path.read_text(encoding="utf-8-sig"), object_pairs_hook=_camera_fields
        )
        if not isinstance(data, dict):
            raise ValueError("camera config must be a JSON object")
        line = data.get("stop_line")
        if not isinstance(line, list) or len(line) != 2:
            raise ValueError("stop_line needs two points")
        start, end = (coordinates(point, 2, "stop_line") for point in line)
        approach = coordinates(data.get("approach_point"), 2, "approach_point")
        signal = coordinates(data.get("signal_roi"), 4, "signal_roi")
        if signal[0] >= signal[2] or signal[1] >= signal[3]:
            raise ValueError("signal_roi needs increasing x and y coordinates")
        margin = data.get("line_margin", 0.005)
        gap = data.get("max_gap_seconds", 0.35)
        if type(margin) not in (int, float) or not 0 < margin < 1:
            raise ValueError("line_margin must be between 0 and 1")
        if type(gap) not in (int, float) or not 0 < gap <= sys.float_info.max:
            raise ValueError("max_gap_seconds must be positive and finite")
        StopLine(start, end, approach, margin)
        return cls(start, end, approach, signal, margin, gap)

    def max_gap_frames(self, fps: float) -> int:
        if not isfinite(fps) or fps <= 0:
            raise ValueError("could not determine video frame rate")
        if not isfinite(self.max_gap_seconds * fps):
            raise ValueError("max_gap_seconds exceeds the video frame range")
        # Interpret decimal settings as entered; e.g. 0.58 * 50 rounds below 29.
        frame_gap = floor(Decimal(str(self.max_gap_seconds)) * Decimal(str(fps)))
        if frame_gap < 1:
            raise ValueError("max_gap_seconds must cover at least one video frame")
        return frame_gap

    def signal_bounds(self, width: int, height: int) -> tuple[int, int, int, int]:
        if width <= 0 or height <= 0:
            raise ValueError("expected positive image dimensions")
        x1, y1, x2, y2 = self.signal
        # Decimal ROI boundaries such as 0.29 * 100 can land just below an integer.
        return (
            floor(Decimal(str(x1)) * width), floor(Decimal(str(y1)) * height),
            ceil(Decimal(str(x2)) * width), ceil(Decimal(str(y2)) * height),
        )


def draw_camera(cv2, frame, camera: Camera) -> None:
    height, width = frame.shape[:2]
    start, end, approach = [
        (min(width - 1, round(x * width)), min(height - 1, round(y * height)))
        for x, y in (camera.start, camera.end, camera.approach)
    ]
    cv2.line(frame, start, end, (0, 220, 255), 2)
    cv2.circle(frame, approach, 6, (255, 160, 0), -1)
    x1, y1, x2, y2 = camera.signal_bounds(width, height)
    cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), (255, 80, 255), 2)


def write_image(cv2, path: Path, frame) -> None:
    try:
        written = cv2.imwrite(str(path), frame)
    except cv2.error as exc:
        raise OSError(f"could not encode image: {path}") from exc
    if not written:
        raise OSError(f"could not write image: {path}")


def encode_signal_crop(cv2, crop) -> bytes:
    ok, png = cv2.imencode(".png", crop)
    if not ok:
        raise OSError("could not encode the signal crop")
    return png.tobytes()


def record_crossing(cv2, args, camera, frame, box, track, vehicle, signals, event_base):
    evidence_name = f"frame-{event_base['after_frame']:08d}-track-{track}"
    context_path = args.output / f"{evidence_name}.jpg"
    before_path = args.output / f"{evidence_name}-signal-before.png"
    after_path = args.output / f"{evidence_name}-signal-after.png"
    before_signal, after_signal = signals
    before_path.write_bytes(before_signal)
    after_path.write_bytes(after_signal)
    context = frame.copy()
    draw_camera(cv2, context, camera)
    x1, y1, x2, y2 = map(round, box)
    cv2.rectangle(context, (x1, y1), (x2, y2), (0, 200, 255), 2)
    cv2.putText(
        context, f"{vehicle} #{track}", (x1, max(y1 - 8, 15)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2,
    )
    write_image(cv2, context_path, context)
    event = {
        **event_base,
        "track_id": track,
        "vehicle": vehicle,
        "model": args.gemma_model,
        "image": context_path.name,
        "signal_images": [before_path.name, after_path.name],
    }
    try:
        signal = read_signal(args.ollama_host, args.gemma_model, *signals, args.timeout)
    except RuntimeError as exc:
        return {**event, "status": "inference_error", "error": str(exc)}

    colors = set(signal.values())
    status = "uncertain"
    if colors == {"red"}:
        status = "red_light_candidate"
    elif len(colors) == 1 and "unknown" not in colors:
        status = "non_red"
    return {**event, "status": status, "signal": signal}


def analyze(cv2, capture, first_frame, camera, args) -> dict[str, int]:
    from ultralytics import YOLO

    fps = capture.get(cv2.CAP_PROP_FPS)
    max_gap = camera.max_gap_frames(fps)
    model = YOLO(args.weights)
    classes = [key for key, name in model.names.items() if name in VEHICLES]
    if not classes:
        raise ValueError("YOLO weights must include at least one supported vehicle class")

    stop_line = StopLine(camera.start, camera.end, camera.approach, camera.margin)
    tracker = CrossingTracker(stop_line, max_gap)
    args.output.mkdir(parents=True, exist_ok=False)
    counts = dict.fromkeys(("red_light_candidate", "non_red", "uncertain", "inference_error"), 0)
    signals = {}
    frame = first_frame
    frame_index = 0

    with (args.output / "events.jsonl").open("w", encoding="utf-8") as log:
        while True:
            height, width = frame.shape[:2]
            x1, y1, x2, y2 = camera.signal_bounds(width, height)
            signals.pop(frame_index - tracker.max_gap - 1, None)
            tracker.expire(frame_index)
            # Keep the pre-inference pixels. Encoding is needed only for evidence,
            # except the first crop which still checks the encoder before tracking.
            crop = frame[y1:y2, x1:x2].copy()
            signal_png = encode_signal_crop(cv2, crop) if frame_index == 0 else None

            result = model.track(
                frame, persist=True, tracker="bytetrack.yaml", classes=classes,
                conf=0.15, device=args.device, verbose=False,
            )[0]
            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                for box, track, cls in zip(
                    boxes.xyxy.cpu().tolist(), boxes.id.cpu().tolist(), boxes.cls.cpu().tolist(),
                    strict=True,
                ):
                    left, top, right, bottom = box
                    track = int(track)
                    point = ((left + right) / (2 * width), bottom / height)
                    crossing = tracker.observe(track, frame_index, point)
                    if crossing is None:
                        continue
                    before, fraction = crossing
                    if signal_png is None:
                        signal_png = encode_signal_crop(cv2, crop)
                    event = record_crossing(
                        cv2, args, camera, frame, box,
                        track, model.names[int(cls)], (signals[before.frame], signal_png),
                        {
                            "before_frame": before.frame,
                            "after_frame": frame_index,
                            "video_seconds": round(
                                (before.frame + fraction * (frame_index - before.frame)) / fps, 3
                            ),
                        },
                    )
                    counts[event["status"]] += 1
                    print(json.dumps(event, ensure_ascii=False), file=log, flush=True)
                    if event["status"] == "inference_error":
                        print(event["error"], file=sys.stderr)

            # Only a retained approach sample can be used as later crossing evidence.
            if any(sample.frame == frame_index for sample in tracker.approaches.values()):
                signals[frame_index] = (
                    signal_png if signal_png is not None else encode_signal_crop(cv2, crop)
                )
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="local video file")
    parser.add_argument("--camera", type=Path, required=True, help="camera configuration JSON")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output", type=Path, help="new directory for evidence and events.jsonl")
    output.add_argument("--preview", type=Path, help="save a calibration preview of the first frame")
    parser.add_argument("--weights", default="yolo26n.pt")
    parser.add_argument("--device", help="YOLO device, e.g. cpu, 0 or mps")
    parser.add_argument("--gemma-model", default="gemma4:e2b")
    parser.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=float, default=120.0, help="Ollama timeout in seconds")
    args = parser.parse_args()

    try:
        if not args.video.is_file():
            raise ValueError(f"video file does not exist: {args.video}")
        if not isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("--timeout must be positive and finite")
        camera = Camera.load(args.camera)
        if args.output:
            ollama_chat_url(args.ollama_host)
        import cv2

        capture = cv2.VideoCapture(str(args.video))
        try:
            ok, first_frame = capture.read()
            if not ok:
                raise OSError(f"could not read video: {args.video}")
            if args.preview:
                if args.preview.exists() and any(
                    args.preview.samefile(path) for path in (args.video, args.camera)
                ):
                    raise ValueError("preview must not overwrite the video or camera configuration")
                draw_camera(cv2, first_frame, camera)
                write_image(cv2, args.preview, first_frame)
                return 0
            counts = analyze(cv2, capture, first_frame, camera, args)
        finally:
            capture.release()
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(json.dumps(counts))
    return 2 if counts["inference_error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
