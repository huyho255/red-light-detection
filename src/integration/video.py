import argparse
import csv
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.config_io import read_config
from src.contracts import Config, Crossing, Frame, Track
from src.integration.pipeline import Modules, load_modules, review_crossing, validate_crossing_frame

LOGGER = logging.getLogger(__name__)
OUTPUT_VIDEO_NAME = "annotated.mp4"
OUTPUT_CSV_NAME = "events.csv"
EVIDENCE_DIRECTORY_NAME = "evidence"
MAX_CONSECUTIVE_READ_FAILURES = 3
CSV_FIELDS = (
    "event_id",
    "video_id",
    "index",
    "time_ms",
    "track_id",
    "category",
    "signal",
    "verdict",
    "reason",
    "used_model",
    "evidence_path",
)
BOX_COLOR = (0, 255, 0)
LINE_COLOR = (0, 255, 255)
ROI_COLOR = (255, 0, 255)
TEXT_COLOR = (255, 255, 255)
PixelSegment = tuple[tuple[int, int], tuple[int, int]]


@dataclass(frozen=True)
class VideoOptions:
    video: Path
    config: Path
    output: Path
    use_gemma: bool


@dataclass
class VideoResources:
    cv2: Any
    capture: Any
    writer: Any
    fps: float
    frame_count: int
    dimensions: tuple[int, int]


@dataclass
class PreviousFrame:
    index: int
    image: Any
    tracks: dict[int, Track]


@dataclass
class VideoRuntime:
    resources: VideoResources
    output_directory: Path
    video_id: str
    scene_breaks: frozenset[int]
    stop_line: PixelSegment | None
    light_roi: PixelSegment | None


@dataclass
class PendingEvidence:
    crossing: Crossing
    paths: list[Path] = field(default_factory=list)


@dataclass
class ProcessedFrame:
    frame: Frame
    tracks_by_id: dict[int, Track]
    crossings: list[Crossing]
    annotated: Any


@dataclass
class VideoSession:
    runtime: VideoRuntime
    modules: Modules
    csv_writer: Any
    frame_index: int = 0
    failed_reads: int = 0
    recovered_reads: int = 0
    previous_frame: PreviousFrame | None = None
    pending: dict[int, PendingEvidence] = field(default_factory=dict)
    last_annotated: Any = None


@dataclass
class EvidenceShot:
    crossing: Crossing
    moment: str
    image: Any
    track: Track


def prepare_output_directory(path: Path) -> Path:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"prepare_output_directory: output is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def open_video(video_path: Path, output_directory: Path) -> VideoResources:
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"open_video: cannot open {video_path}")
    writer = None
    try:
        fps, width, height, frame_count = _video_properties(capture, cv2)
        output_path = output_directory / OUTPUT_VIDEO_NAME
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise OSError(f"open_video: cannot create {output_path}")
    except (OSError, ValueError, RuntimeError, cv2.error):
        try:
            capture.release()
        finally:
            if writer is not None:
                writer.release()
        raise
    return VideoResources(cv2, capture, writer, fps, frame_count, (width, height))


def _video_properties(capture: Any, cv2: Any) -> tuple[float, int, int, int]:
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width_value = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height_value = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count_value = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"open_video: FPS must be finite and positive, got {fps!r}")
    dimensions = (width_value, height_value)
    if any(not math.isfinite(size) or size <= 0 for size in dimensions):
        raise ValueError(f"open_video: invalid frame size {width_value}x{height_value}")
    frame_count = max(0, int(frame_count_value)) if math.isfinite(frame_count_value) else 0
    return fps, int(width_value), int(height_value), frame_count


def run_video(options: VideoOptions) -> Path:
    config = read_config(options.config)
    config["use_gemma"] = options.use_gemma
    video_id = uuid4().hex
    config["video_id"] = video_id
    output_directory = prepare_output_directory(options.output)
    try:
        modules = load_modules(config)
    except (KeyError, TypeError) as error:
        raise ValueError(f"run_video: invalid camera configuration: {error}") from error
    resources = open_video(options.video, output_directory)
    try:
        runtime = _build_runtime(config, resources, output_directory)
        return _run_open_video(runtime, modules)
    finally:
        try:
            resources.capture.release()
        finally:
            resources.writer.release()


def _build_runtime(
    config: Config, resources: VideoResources, output_directory: Path
) -> VideoRuntime:
    settings = config.get("violation", config)
    stop_line, light_roi = _overlay_geometry(settings, resources.dimensions)
    return VideoRuntime(
        resources, output_directory, config["video_id"],
        frozenset(settings.get("scene_breaks", ())), stop_line, light_roi,
    )


def _run_open_video(runtime: VideoRuntime, modules: Modules) -> Path:
    (runtime.output_directory / EVIDENCE_DIRECTORY_NAME).mkdir(exist_ok=True)
    csv_path = runtime.output_directory / OUTPUT_CSV_NAME
    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        csv_writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        csv_writer.writeheader()
        session = VideoSession(runtime, modules, csv_writer)
        _process_frames(session)
    return runtime.output_directory


def _process_frames(session: VideoSession) -> None:
    while True:
        image = _read_frame(session)
        if image is None:
            break
        if image.shape[:2][::-1] != session.runtime.resources.dimensions:
            raise ValueError(f"unexpected frame size at index {session.frame_index}")
        if session.recovered_reads:
            _write_recovered_frames(session, image)
        result = _process_frame(session, image)
        session.runtime.resources.writer.write(result.annotated)
        session.last_annotated = result.annotated
        # Only a tracked vehicle can contribute a before shot.
        session.previous_frame = (
            PreviousFrame(
                result.frame.index,
                image.copy(),
                result.tracks_by_id,
            )
            if result.tracks_by_id else None
        )
        session.frame_index += 1
    if session.last_annotated is None:
        raise OSError("no decodable video frames")
    _finish_pending(session)


def _read_frame(session: VideoSession) -> Any | None:
    capture = session.runtime.resources.capture
    while session.failed_reads < MAX_CONSECUTIVE_READ_FAILURES:
        is_read, image = capture.read()
        if is_read and image is not None:
            if not session.failed_reads:
                return image
            session.recovered_reads = _recovered_gap(session)
            session.frame_index -= session.failed_reads - session.recovered_reads
            if session.recovered_reads:
                LOGGER.warning("skipped %s unreadable video frame(s)", session.recovered_reads)
            session.failed_reads = 0
            return image
        session.failed_reads += 1
        session.frame_index += 1
    session.frame_index -= session.failed_reads
    if session.runtime.resources.frame_count > session.frame_index:
        LOGGER.warning(
            "video ended before its reported frame count: %s/%s frames",
            session.frame_index,
            session.runtime.resources.frame_count,
        )
    return None


def _recovered_gap(session: VideoSession) -> int:
    failures = session.failed_reads
    if not failures:
        return 0
    resources = session.runtime.resources
    position = float(resources.capture.get(resources.cv2.CAP_PROP_POS_FRAMES))
    first_expected = session.frame_index - failures
    # A failed read may retry the same frame without consuming it.
    if position.is_integer() and first_expected <= position - 1 <= session.frame_index:
        return int(position) - 1 - first_expected
    return failures


def _write_recovered_frames(session: VideoSession, current: Any) -> None:
    filler = session.last_annotated if session.last_annotated is not None else current
    for _ in range(session.recovered_reads):
        session.runtime.resources.writer.write(filler)
    session.recovered_reads = 0


def _process_frame(session: VideoSession, image: Any) -> ProcessedFrame:
    timestamp = round(session.frame_index * 1000 / session.runtime.resources.fps)
    frame = Frame(session.runtime.video_id, session.frame_index, timestamp, image)
    tracks = session.modules.detector.detect(frame)
    crossings = session.modules.monitor.observe(frame, tracks)
    for crossing in crossings:
        validate_crossing_frame(crossing, frame, tracks)
    tracks_by_id = {track.track_id: track for track in tracks}
    result = ProcessedFrame(frame, tracks_by_id, crossings, image.copy())
    if frame.index in session.runtime.scene_breaks:
        _finish_pending(session)
        session.previous_frame = None
    _resolve_pending(session, result)
    _start_pending(session, result)
    _annotate_frame(session, result)
    return result


def _resolve_pending(session: VideoSession, result: ProcessedFrame) -> None:
    for track_id, pending in tuple(session.pending.items()):
        track = result.tracks_by_id.get(track_id)
        if track is not None and result.frame.index == pending.crossing.index + 1:
            pending.paths.append(
                _save_evidence(
                    session,
                    EvidenceShot(pending.crossing, "after", result.frame.image, track),
                )
            )
        _write_decision(session, pending)
        del session.pending[track_id]


def _start_pending(session: VideoSession, result: ProcessedFrame) -> None:
    for crossing in result.crossings:
        track_id = crossing.track.track_id
        if track_id in session.pending:
            raise ValueError(f"_start_pending: duplicate pending track {track_id}")
        evidence = PendingEvidence(crossing)
        previous = session.previous_frame
        if previous is not None and previous.index + 1 == result.frame.index:
            old_track = previous.tracks.get(track_id)
            if old_track is not None:
                evidence.paths.append(
                    _save_evidence(
                        session,
                        EvidenceShot(crossing, "before", previous.image, old_track),
                    )
                )
        evidence.paths.append(
            _save_evidence(
                session,
                EvidenceShot(crossing, "crossing", result.frame.image, crossing.track),
            )
        )
        session.pending[track_id] = evidence


def _save_evidence(session: VideoSession, shot: EvidenceShot) -> Path:
    evidence_directory = session.runtime.output_directory / EVIDENCE_DIRECTORY_NAME
    safe_event_id = shot.crossing.event_id.replace(":", "_")
    image_path = evidence_directory / f"{safe_event_id}_{shot.moment}.jpg"
    annotated = shot.image.copy()
    _draw_box(session, annotated, shot.track)
    cv2 = session.runtime.resources.cv2
    temporary_path = image_path.with_suffix(".tmp.jpg")
    try:
        if not cv2.imwrite(str(temporary_path), annotated):
            raise OSError(f"_save_evidence: cannot write {image_path}")
        temporary_path.replace(image_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return image_path


def _write_decision(session: VideoSession, pending: PendingEvidence) -> None:
    crossing = pending.crossing
    image_paths = tuple(str(path) for path in pending.paths)
    decision = review_crossing(crossing, session.modules, image_paths)
    session.csv_writer.writerow(
        {
            "event_id": crossing.event_id,
            "video_id": crossing.video_id,
            "index": crossing.index,
            "time_ms": crossing.time_ms,
            "track_id": crossing.track.track_id,
            "category": crossing.track.category,
            "signal": crossing.signal,
            "verdict": decision.verdict,
            "reason": decision.reason,
            "used_model": decision.used_model,
            "evidence_path": ";".join(
                path.relative_to(session.runtime.output_directory).as_posix()
                for path in pending.paths
            ),
        }
    )


def _finish_pending(session: VideoSession) -> None:
    for pending in session.pending.values():
        _write_decision(session, pending)
    session.pending.clear()


def _draw_box(session: VideoSession, image: Any, track: Track) -> None:
    height, width = image.shape[:2]
    left, top, right, bottom = track.bbox
    first = (max(0, math.floor(left)), max(0, math.floor(top)))
    second = (min(width - 1, math.ceil(right) - 1), min(height - 1, math.ceil(bottom) - 1))
    session.runtime.resources.cv2.rectangle(image, first, second, BOX_COLOR, 2)


def _overlay_geometry(
    config: Config, dimensions: tuple[int, int]
) -> tuple[PixelSegment | None, PixelSegment | None]:
    width, height = dimensions
    line_pixels = None
    roi_pixels = None
    line = config.get("stop_line")
    if isinstance(line, list) and len(line) == 2:
        start = (round(line[0][0] * width), round(line[0][1] * height))
        end = (round(line[1][0] * width), round(line[1][1] * height))
        line_pixels = (start, end)
    roi = config.get("light_roi", config.get("signal_roi"))
    if isinstance(roi, list) and len(roi) == 4:
        x1, y1, x2, y2 = roi
        left, top = round(x1 * width), round(y1 * height)
        right, bottom = round(x2 * width), round(y2 * height)
        if left < right and top < bottom:
            roi_pixels = ((left, top), (right - 1, bottom - 1))
    return line_pixels, roi_pixels


def _draw_roi(session: VideoSession, image: Any) -> None:
    runtime = session.runtime
    cv2 = runtime.resources.cv2
    if runtime.stop_line is not None:
        cv2.line(image, *runtime.stop_line, LINE_COLOR, 2)
    if runtime.light_roi is not None:
        cv2.rectangle(image, *runtime.light_roi, ROI_COLOR, 2)


def _annotate_frame(session: VideoSession, result: ProcessedFrame) -> None:
    cv2 = session.runtime.resources.cv2
    for track in result.tracks_by_id.values():
        _draw_box(session, result.annotated, track)
        cv2.putText(
            result.annotated,
            f"{track.track_id} {track.category}",
            (round(track.bbox[0]), max(15, round(track.bbox[1]) - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            BOX_COLOR,
            1,
        )
    _draw_roi(session, result.annotated)
    status = ", ".join(event.event_id for event in result.crossings) or "monitoring"
    signal = session.modules.monitor.signal
    text = f"{result.frame.time_ms} ms | signal: {signal} | {status}"
    cv2.putText(
        result.annotated,
        text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        TEXT_COLOR,
        2,
    )


def parse_options(arguments: list[str] | None = None) -> VideoOptions:
    parser = argparse.ArgumentParser(description="Analyze one traffic video.")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--use-gemma", action="store_true")
    values = parser.parse_args(arguments)
    return VideoOptions(values.video, values.config, values.output, values.use_gemma)


def main(arguments: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    options = parse_options(arguments)
    try:
        output = run_video(options)
    except (OSError, ValueError, RuntimeError) as error:
        LOGGER.error("%s", error)
        return 2
    LOGGER.info("Video analysis completed: %s", output)
    return 0
