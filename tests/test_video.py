import csv
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from src.contracts import Crossing, Decision, Evidence, Frame, Track
from src.integration import video
from src.integration.video import VideoOptions, run_video

FRAME_SIZE = (100, 100, 3)
VIDEO_FPS = 25.0
TRACKS = (
    Track(7, "car", (10, 10, 30, 40), 0.9),
    Track(8, "truck", (40, 10, 60, 40), 0.8),
)


class FakeImage:
    shape = FRAME_SIZE

    def copy(self) -> "FakeImage":
        return FakeImage()


class FakeCapture:
    def __init__(
        self,
        frames: list[tuple[bool, FakeImage | None]],
        fps: float = VIDEO_FPS,
        opened: bool = True,
    ) -> None:
        self.frames = list(frames)
        self.frame_count = len(frames)
        self.fps = fps
        self.opened = opened
        self.released = False
        self.position = 0
        self.advance_on_failure = True

    def isOpened(self) -> bool:
        return self.opened

    def get(self, property_id: int) -> float:
        return {
            FakeCV2.CAP_PROP_FPS: self.fps,
            FakeCV2.CAP_PROP_FRAME_WIDTH: FRAME_SIZE[1],
            FakeCV2.CAP_PROP_FRAME_HEIGHT: FRAME_SIZE[0],
            FakeCV2.CAP_PROP_FRAME_COUNT: self.frame_count,
            FakeCV2.CAP_PROP_POS_FRAMES: self.position,
        }[property_id]

    def read(self) -> tuple[bool, FakeImage | None]:
        if self.frames:
            is_read, image = self.frames.pop(0)
            if is_read or self.advance_on_failure:
                self.position += 1
            return is_read, image
        return False, None

    def release(self) -> None:
        self.released = True


class FakeWriter:
    def __init__(self, opened: bool = True) -> None:
        self.frames: list[FakeImage] = []
        self.opened = opened
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def write(self, image: FakeImage) -> None:
        self.frames.append(image)

    def release(self) -> None:
        self.released = True


class FakeCV2:
    CAP_PROP_FPS = 1
    CAP_PROP_FRAME_WIDTH = 2
    CAP_PROP_FRAME_HEIGHT = 3
    CAP_PROP_FRAME_COUNT = 4
    CAP_PROP_POS_FRAMES = 5
    FONT_HERSHEY_SIMPLEX = 0
    error = RuntimeError

    def __init__(
        self,
        frames: list[tuple[bool, FakeImage | None]] | None = None,
        fps: float = VIDEO_FPS,
        opened: bool = True,
        writer_opened: bool = True,
    ) -> None:
        frames = frames or []
        self.capture = FakeCapture(frames, fps, opened)
        self.writer = FakeWriter(writer_opened)

    def VideoCapture(self, path: str) -> FakeCapture:
        del path
        return self.capture

    def VideoWriter_fourcc(self, *_codec: str) -> int:
        return len(_codec)

    def VideoWriter(self, *_args: Any) -> FakeWriter:
        if len(_args) != 4:
            raise ValueError("VideoWriter expects four arguments")
        return self.writer

    def rectangle(self, *_args: Any) -> None:
        del _args
        return None

    def line(self, *_args: Any) -> None:
        del _args
        return None

    def putText(self, *_args: Any) -> None:
        del _args
        return None

    def imwrite(self, path: str, _image: FakeImage) -> bool:
        if not isinstance(_image, FakeImage):
            return False
        Path(path).write_bytes(b"evidence")
        return True


class FakeDetector:
    def __init__(self, tracks_by_index: dict[int, list[Track]]) -> None:
        self.tracks_by_index = tracks_by_index
        self.frames: list[Frame] = []

    def detect(self, frame: Frame) -> list[Track]:
        self.frames.append(frame)
        return self.tracks_by_index.get(frame.index, [])


class FakeMonitor:
    signal: str = "red"

    def observe(self, frame: Frame, tracks: list[Track]) -> list[Crossing]:
        if frame.index != 1:
            return []
        return [
            Crossing(
                f"{frame.video_id}:{track.track_id}:{frame.index}",
                frame.video_id,
                frame.index,
                frame.time_ms,
                track,
                "red",
            )
            for track in tracks
        ]


class FakeReviewer:
    def __init__(self) -> None:
        self.evidence: list[Evidence] = []

    def evaluate(self, evidence: Evidence) -> Decision:
        self.evidence.append(evidence)
        return Decision(evidence.crossing.event_id, "candidate", "test, red", False)


class VideoRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps({}), encoding="utf-8")
        self.video_path = self.root / "input.mp4"
        self.output_path = self.root / "output"
        self.install_fake_cv2(FakeCV2())

    def install_fake_cv2(self, fake_cv2: FakeCV2) -> None:
        if hasattr(self, "cv2_patch"):
            self.cv2_patch.stop()
        self.fake_cv2 = fake_cv2
        self.cv2_patch = patch.dict(sys.modules, {"cv2": fake_cv2})
        self.cv2_patch.start()
        self.addCleanup(self.cv2_patch.stop)

    def make_options(self, use_gemma: bool = False) -> VideoOptions:
        return VideoOptions(
            self.video_path,
            self.config_path,
            self.output_path,
            use_gemma,
        )

    def make_modules(
        self, tracks_by_index: dict[int, list[Track]] | None = None
    ) -> SimpleNamespace:
        detector = FakeDetector(tracks_by_index or {})
        monitor = FakeMonitor()
        reviewer = FakeReviewer()
        modules = SimpleNamespace(
            detector=detector,
            monitor=monitor,
            reviewer=reviewer,
        )
        return modules

    def test_bad_fps_and_unreadable_file_release_capture(self) -> None:
        self.fake_cv2.capture.fps = 0
        with (
            patch("src.integration.video.load_modules", return_value=self.make_modules()),
            self.assertRaisesRegex(ValueError, "FPS"),
        ):
            run_video(self.make_options())
        self.assertTrue(self.fake_cv2.capture.released)

        self.output_path = self.root / "bad-open"
        self.install_fake_cv2(FakeCV2(opened=False))
        with (
            patch("src.integration.video.load_modules", return_value=self.make_modules()),
            self.assertRaisesRegex(OSError, "cannot open"),
        ):
            run_video(self.make_options())
        self.assertTrue(self.fake_cv2.capture.released)

        self.output_path = self.root / "bad-writer"
        self.install_fake_cv2(FakeCV2(writer_opened=False))
        with (
            patch("src.integration.video.load_modules", return_value=self.make_modules()),
            self.assertRaisesRegex(OSError, "cannot create"),
        ):
            run_video(self.make_options())
        self.assertTrue(self.fake_cv2.capture.released)
        self.assertTrue(self.fake_cv2.writer.released)

    def test_retry_same_output_after_unreadable_input(self) -> None:
        self.install_fake_cv2(FakeCV2(opened=False))
        with (
            patch("src.integration.video.load_modules", return_value=self.make_modules()),
            self.assertRaisesRegex(OSError, "cannot open"),
        ):
            run_video(self.make_options())
        self.install_fake_cv2(FakeCV2([(True, FakeImage())]))
        with patch("src.integration.video.load_modules", return_value=self.make_modules()):
            self.assertEqual(run_video(self.make_options()), self.output_path)
        self.assertEqual(len(self.fake_cv2.writer.frames), 1)

    def test_retry_after_invalid_camera_config_leaves_no_video_file(self) -> None:
        self.install_fake_cv2(FakeCV2([(True, FakeImage())]))

        def open_writer(path: str, *_args: Any) -> FakeWriter:
            Path(path).write_bytes(b"video header")
            return self.fake_cv2.writer

        with (
            patch("src.integration.video.load_modules", side_effect=KeyError("stop_line")),
            patch.object(self.fake_cv2, "VideoWriter", side_effect=open_writer),
            self.assertRaisesRegex(ValueError, "camera configuration.*stop_line"),
        ):
            run_video(self.make_options())
        self.assertFalse((self.output_path / "annotated.mp4").exists())

        with patch("src.integration.video.load_modules", return_value=self.make_modules()):
            self.assertEqual(run_video(self.make_options()), self.output_path)

    def test_multi_vehicle_csv_video_and_ordered_evidence(self) -> None:
        frame_reads = [(True, FakeImage()) for _ in range(3)]
        self.install_fake_cv2(FakeCV2(frame_reads))
        tracks_by_index = {index: list(TRACKS) for index in range(3)}
        modules = self.make_modules(tracks_by_index)
        with patch("src.integration.video.load_modules", return_value=modules):
            run_video(self.make_options())

        with (self.output_path / "events.csv").open(
            encoding="utf-8", newline=""
        ) as csv_file:
            rows = list(csv.DictReader(csv_file))
        self.assertEqual(len(rows), 2)
        self.assertEqual([row["time_ms"] for row in rows], ["40", "40"])
        self.assertEqual(len(self.fake_cv2.writer.frames), 3)
        self.assertEqual(len(modules.reviewer.evidence), 2)
        first_event_images = modules.reviewer.evidence[0].images
        self.assertEqual(
            [Path(path).name.rsplit("_", 1)[-1] for path in first_event_images],
            ["before.jpg", "crossing.jpg", "after.jpg"],
        )
        for row in rows:
            self.assertEqual(row["reason"], "test, red")
            self.assertEqual(row["used_model"], "False")
            paths = row["evidence_path"].split(";")
            self.assertEqual(len(paths), 3)
            self.assertTrue(all((self.output_path / path).is_file() for path in paths))

    def test_vehicle_lookup_handles_reordered_and_missing_tracks(self) -> None:
        self.install_fake_cv2(FakeCV2([(True, FakeImage()) for _ in range(3)]))
        modules = self.make_modules({
            0: list(reversed(TRACKS)),
            1: list(TRACKS),
            2: [TRACKS[1]],
        })
        with patch("src.integration.video.load_modules", return_value=modules):
            run_video(self.make_options())
        first, second = modules.reviewer.evidence
        self.assertEqual(first.crossing.track.track_id, TRACKS[0].track_id)
        self.assertEqual(second.crossing.track.track_id, TRACKS[1].track_id)
        self.assertEqual(
            [Path(path).name.rsplit("_", 1)[-1] for path in first.images],
            ["before.jpg", "crossing.jpg"],
        )
        self.assertEqual(
            [Path(path).name.rsplit("_", 1)[-1] for path in second.images],
            ["before.jpg", "crossing.jpg", "after.jpg"],
        )

    def test_stale_crossing_cannot_claim_current_video_evidence(self) -> None:
        self.install_fake_cv2(FakeCV2([(True, FakeImage())]))
        modules = self.make_modules({0: [TRACKS[0]]})
        stale = Crossing("previous:7:0", "previous", 0, 0, TRACKS[0], "red")
        with (
            patch("src.integration.video.load_modules", return_value=modules),
            patch.object(modules.monitor, "observe", return_value=[stale]),
            self.assertRaisesRegex(ValueError, "current frame"),
        ):
            run_video(self.make_options())
        self.assertFalse(any((self.output_path / "evidence").iterdir()))
        self.assertEqual(modules.reviewer.evidence, [])

    def test_invalid_crossing_id_cannot_name_evidence(self) -> None:
        frames = [(True, FakeImage()) for _ in range(2)]
        self.install_fake_cv2(FakeCV2(frames))
        modules = self.make_modules({1: [TRACKS[0]]})
        observe = modules.monitor.observe

        def with_invalid_id(frame: Frame, tracks: list[Track]) -> list[Crossing]:
            return [
                replace(crossing, event_id="unexpected")
                for crossing in observe(frame, tracks)
            ]

        with (
            patch("src.integration.video.load_modules", return_value=modules),
            patch.object(modules.monitor, "observe", side_effect=with_invalid_id),
            self.assertRaisesRegex(ValueError, "event_id"),
        ):
            run_video(self.make_options())
        self.assertFalse(any((self.output_path / "evidence").iterdir()))
        self.assertEqual(modules.reviewer.evidence, [])

    def test_crossing_with_stale_vehicle_box_cannot_save_evidence(self) -> None:
        self.install_fake_cv2(FakeCV2([(True, FakeImage()) for _ in range(2)]))
        modules = self.make_modules({1: [TRACKS[0]]})
        observe = modules.monitor.observe

        def with_stale_track(frame: Frame, tracks: list[Track]) -> list[Crossing]:
            return [
                replace(crossing, track=replace(crossing.track, bbox=(1, 1, 5, 5)))
                for crossing in observe(frame, tracks)
            ]

        with (
            patch("src.integration.video.load_modules", return_value=modules),
            patch.object(modules.monitor, "observe", side_effect=with_stale_track),
            self.assertRaisesRegex(ValueError, "current detection"),
        ):
            run_video(self.make_options())
        self.assertFalse(any((self.output_path / "evidence").iterdir()))
        self.assertEqual(modules.reviewer.evidence, [])

    def test_no_track_frames_do_not_copy_unused_raw_images(self) -> None:
        self.install_fake_cv2(FakeCV2([(True, FakeImage()) for _ in range(3)]))
        modules = self.make_modules({0: [TRACKS[0]], 2: [TRACKS[1]]})
        with (
            patch("src.integration.video.load_modules", return_value=modules),
            patch.object(FakeImage, "copy", autospec=True, side_effect=FakeImage.copy) as copy,
        ):
            run_video(self.make_options())
        self.assertEqual(len(self.fake_cv2.writer.frames), 3)
        self.assertEqual(copy.call_count, 5)
        self.assertEqual(modules.reviewer.evidence, [])

    def test_empty_event_list_writes_header_only(self) -> None:
        self.install_fake_cv2(FakeCV2([(True, FakeImage()), (True, FakeImage())]))
        modules = self.make_modules({0: [TRACKS[0]], 1: []})
        with patch("src.integration.video.load_modules", return_value=modules):
            run_video(self.make_options())

        with (self.output_path / "events.csv").open(
            encoding="utf-8", newline=""
        ) as csv_file:
            rows = list(csv.DictReader(csv_file))
        self.assertEqual(len(rows), 0)
        self.assertEqual(modules.reviewer.evidence, [])
        self.assertEqual(len(self.fake_cv2.writer.frames), 2)

    def test_failed_evidence_encode_keeps_only_completed_photos(self) -> None:
        for should_raise in (False, True):
            with self.subTest(encoder_exception=should_raise):
                self.output_path = self.root / f"failed-evidence-{should_raise}"
                frames = [(True, FakeImage()) for _ in range(2)]
                self.install_fake_cv2(FakeCV2(frames))
                modules = self.make_modules({i: [TRACKS[0]] for i in range(2)})
                original_write = self.fake_cv2.imwrite

                def broken_write(path: str, image: FakeImage) -> bool:
                    if "_crossing" in path:
                        Path(path).write_bytes(b"truncated")
                        if should_raise:
                            raise RuntimeError("encoder failed")
                        return False
                    return original_write(path, image)

                with (
                    patch("src.integration.video.load_modules", return_value=modules),
                    patch.object(self.fake_cv2, "imwrite", side_effect=broken_write),
                    self.assertRaises((OSError, RuntimeError)),
                ):
                    run_video(self.make_options())
                completed, = (self.output_path / "evidence").iterdir()
                self.assertTrue(completed.name.endswith("_before.jpg"))
                self.assertEqual(completed.read_bytes(), b"evidence")
                self.assertEqual(modules.reviewer.evidence, [])

    def test_clip_ending_after_crossing_reviews_available_images(self) -> None:
        self.install_fake_cv2(FakeCV2([(True, FakeImage()), (True, FakeImage())]))
        modules = self.make_modules({0: [], 1: [TRACKS[0]]})
        with patch("src.integration.video.load_modules", return_value=modules):
            run_video(self.make_options(use_gemma=True))

        evidence = modules.reviewer.evidence[0]
        self.assertEqual(len(evidence.images), 1)
        self.assertIn("crossing.jpg", evidence.images[0])

    def test_dropped_frame_preserves_timestamp_gap_and_resets_per_clip(self) -> None:
        self.install_fake_cv2(
            FakeCV2([(True, FakeImage()), (False, None), (True, FakeImage())])
        )
        first_modules = self.make_modules()
        second_modules = self.make_modules()
        module_runs = [first_modules, second_modules]
        with patch(
            "src.integration.video.load_modules", side_effect=module_runs
        ) as module_loader:
            run_video(self.make_options())
            first_video_id = module_loader.call_args.args[0]["video_id"]
            first_writer = self.fake_cv2.writer
            self.output_path = self.root / "output-second"
            self.install_fake_cv2(FakeCV2([(True, FakeImage())]))
            run_video(self.make_options(use_gemma=True))
            second_config = module_loader.call_args.args[0]

        self.assertEqual(
            [frame.index for frame in first_modules.detector.frames], [0, 2]
        )
        self.assertEqual(
            [frame.time_ms for frame in first_modules.detector.frames], [0, 80]
        )
        self.assertEqual([frame.index for frame in second_modules.detector.frames], [0])
        self.assertEqual(len(first_writer.frames), 3)
        self.assertIs(first_writer.frames[1], first_writer.frames[0])
        self.assertEqual(len(self.fake_cv2.writer.frames), 1)
        self.assertNotEqual(first_video_id, second_config["video_id"])
        self.assertFalse(module_runs[0].reviewer.evidence)
        self.assertTrue(second_config["use_gemma"])

    def test_gap_helpers_run_only_when_recovery_is_needed(self) -> None:
        frames = [(True, FakeImage()), (False, None), (True, FakeImage()), (True, FakeImage())]
        self.install_fake_cv2(FakeCV2(frames))
        modules = self.make_modules()
        with (
            patch("src.integration.video.load_modules", return_value=modules),
            patch.object(video, "_recovered_gap", wraps=video._recovered_gap) as gap,
            patch.object(video, "_write_recovered_frames", wraps=video._write_recovered_frames) as fill,
        ):
            run_video(self.make_options())
        self.assertEqual(gap.call_count, 1)
        self.assertEqual(fill.call_count, 1)
        self.assertEqual([frame.index for frame in modules.detector.frames], [0, 2, 3])
        self.assertEqual(len(self.fake_cv2.writer.frames), 4)

    def test_retry_without_decoder_advance_does_not_add_phantom_frame(self) -> None:
        frames = [(True, FakeImage()), (False, None), (True, FakeImage())]
        self.install_fake_cv2(FakeCV2(frames))
        self.fake_cv2.capture.advance_on_failure = False
        modules = self.make_modules()
        with patch("src.integration.video.load_modules", return_value=modules):
            run_video(self.make_options())
        self.assertEqual([frame.index for frame in modules.detector.frames], [0, 1])
        self.assertEqual([frame.time_ms for frame in modules.detector.frames], [0, 40])
        self.assertEqual(len(self.fake_cv2.writer.frames), 2)

    def test_unavailable_decoder_position_retains_gap_fallback(self) -> None:
        frames = [(True, FakeImage()), (False, None), (True, FakeImage())]
        self.install_fake_cv2(FakeCV2(frames))
        self.fake_cv2.capture.advance_on_failure = False
        capture = self.fake_cv2.capture
        read_property = capture.get
        modules = self.make_modules()
        with (
            patch("src.integration.video.load_modules", return_value=modules),
            patch.object(
                capture, "get",
                side_effect=lambda prop: 0.0 if prop == FakeCV2.CAP_PROP_POS_FRAMES else read_property(prop),
            ),
        ):
            run_video(self.make_options())
        self.assertEqual([frame.index for frame in modules.detector.frames], [0, 2])
        self.assertEqual(len(self.fake_cv2.writer.frames), 3)

    def test_no_after_photo_across_decode_gap(self) -> None:
        frames = [(True, FakeImage()), (True, FakeImage()), (False, None), (True, FakeImage())]
        self.install_fake_cv2(FakeCV2(frames))
        modules = self.make_modules({i: [TRACKS[0]] for i in (0, 1, 3)})
        with patch("src.integration.video.load_modules", return_value=modules):
            run_video(self.make_options())
        evidence, = modules.reviewer.evidence
        self.assertEqual(len(evidence.images), 2)
        self.assertTrue(evidence.images[-1].endswith("_crossing.jpg"))

    def test_empty_stream_fails_and_releases_handles(self) -> None:
        with patch("src.integration.video.load_modules", return_value=self.make_modules()):
            with self.assertRaisesRegex(OSError, "decodable"):
                run_video(self.make_options())
        self.assertTrue(self.fake_cv2.capture.released)
        self.assertTrue(self.fake_cv2.writer.released)

    def test_truncated_video_reports_actual_position(self) -> None:
        self.install_fake_cv2(FakeCV2([(True, FakeImage())]))
        self.fake_cv2.capture.frame_count = 3
        with patch("src.integration.video.load_modules", return_value=self.make_modules()):
            with self.assertLogs("src.integration.video", level="WARNING") as log:
                run_video(self.make_options())
        self.assertIn("1/3 frames", log.output[-1])

    def test_missing_first_frame_preserves_video_duration(self) -> None:
        self.install_fake_cv2(FakeCV2([(False, None), (True, FakeImage())]))
        modules = self.make_modules()
        with patch("src.integration.video.load_modules", return_value=modules):
            run_video(self.make_options())
        self.assertEqual(len(self.fake_cv2.writer.frames), 2)
        self.assertEqual([f.time_ms for f in modules.detector.frames], [40])

    def test_bom_config_loads_before_video_analysis(self) -> None:
        self.config_path.write_text("{}", encoding="utf-8-sig")
        self.install_fake_cv2(FakeCV2([(True, FakeImage())]))
        with patch("src.integration.video.load_modules", return_value=self.make_modules()):
            run_video(self.make_options())
        self.assertEqual(len(self.fake_cv2.writer.frames), 1)

    def test_nested_calibration_controls_overlay(self) -> None:
        settings = {"stop_line": [[0.2, 0.3], [0.9, 0.4]], "light_roi": [0, 0, 0.1, 0.2]}
        self.config_path.write_text(json.dumps({"violation": settings}), encoding="utf-8")
        self.install_fake_cv2(FakeCV2([(True, FakeImage())]))
        with (
            patch("src.integration.video.load_modules", return_value=self.make_modules()),
            patch.object(self.fake_cv2, "line") as line,
            patch.object(self.fake_cv2, "rectangle") as rectangle,
        ):
            run_video(self.make_options())
        self.assertEqual(line.call_args.args[1:3], ((20, 30), (90, 40)))
        rectangle.assert_called_once()

    def test_edge_vehicle_box_draws_only_covered_pixel_bounds(self) -> None:
        self.install_fake_cv2(FakeCV2([(True, FakeImage())]))
        edge = Track(7, "car", (99.6, 96.6, 100, 99), 0.9)
        with (
            patch("src.integration.video.load_modules", return_value=self.make_modules({0: [edge]})),
            patch.object(self.fake_cv2, "rectangle") as rectangle,
        ):
            run_video(self.make_options())
        self.assertEqual(rectangle.call_args.args[1:3], ((99, 96), (99, 98)))

    def test_overlay_geometry_is_prepared_once_per_video(self) -> None:
        class CameraSettings(dict):
            lookups: list[str] = []

            def get(self, key: str, default: Any = None) -> Any:
                self.lookups.append(key)
                return super().get(key, default)

        settings = CameraSettings({
            "stop_line": [[0.2, 0.3], [0.9, 0.4]],
            "light_roi": [0.1, 0.2, 0.9, 0.8],
            "scene_breaks": [2],
        })
        self.install_fake_cv2(FakeCV2([(True, FakeImage()) for _ in range(3)]))
        with (
            patch("src.integration.video.read_config", return_value={"violation": settings}),
            patch("src.integration.video.load_modules", return_value=self.make_modules()),
            patch.object(self.fake_cv2, "line") as line,
            patch.object(self.fake_cv2, "rectangle") as rectangle,
        ):
            run_video(self.make_options())
        self.assertEqual(settings.lookups.count("stop_line"), 1)
        self.assertEqual(settings.lookups.count("light_roi"), 1)
        self.assertEqual(settings.lookups.count("scene_breaks"), 1)
        self.assertEqual([call.args[1:3] for call in line.call_args_list], [((20, 30), (90, 40))] * 3)
        self.assertEqual([call.args[1:3] for call in rectangle.call_args_list], [((10, 20), (89, 79))] * 3)

    def test_roi_excludes_pixels_outside_sample(self) -> None:
        self.config_path.write_text('{"light_roi":[0.1,0.2,1,1]}', encoding="utf-8")
        self.install_fake_cv2(FakeCV2([(True, FakeImage())]))
        with (
            patch("src.integration.video.load_modules", return_value=self.make_modules()),
            patch.object(self.fake_cv2, "rectangle") as rectangle,
        ):
            run_video(self.make_options())
        self.assertEqual(rectangle.call_args.args[1:3], ((10, 20), (99, 99)))

    def test_reused_id_across_cut_does_not_supply_after_photo(self) -> None:
        self.config_path.write_text('{"scene_breaks":[2]}', encoding="utf-8")
        self.install_fake_cv2(FakeCV2([(True, FakeImage()) for _ in range(3)]))
        modules = self.make_modules({i: [TRACKS[0]] for i in range(3)})
        with patch("src.integration.video.load_modules", return_value=modules):
            run_video(self.make_options())
        evidence, = modules.reviewer.evidence
        self.assertEqual(len(evidence.images), 2)
        self.assertTrue(evidence.images[-1].endswith("_crossing.jpg"))

    def test_resolution_change_fails_before_silent_frame_loss(self) -> None:
        changed = FakeImage()
        changed.shape = (90, 100, 3)
        self.install_fake_cv2(FakeCV2([(True, FakeImage()), (True, changed)]))
        with patch("src.integration.video.load_modules", return_value=self.make_modules()):
            with self.assertRaisesRegex(ValueError, "frame size"):
                run_video(self.make_options())
        self.assertEqual(len(self.fake_cv2.writer.frames), 1)

    def test_writer_finalized_when_open_fails_and_capture_release_raises(self) -> None:
        self.install_fake_cv2(FakeCV2(writer_opened=False))
        with (
            patch("src.integration.video.load_modules", return_value=self.make_modules()),
            patch.object(
                self.fake_cv2.capture, "release", side_effect=OSError("release failed")
            ),
            self.assertRaisesRegex(OSError, "release failed"),
        ):
            run_video(self.make_options())
        self.assertTrue(self.fake_cv2.writer.released)

    def test_writer_finalized_after_capture_release_error(self) -> None:
        self.install_fake_cv2(FakeCV2([(True, FakeImage())]))
        with (
            patch("src.integration.video.load_modules", return_value=self.make_modules()),
            patch.object(self.fake_cv2.capture, "release", side_effect=OSError("release failed")),
        ):
            with self.assertRaisesRegex(OSError, "release failed"):
                run_video(self.make_options())
        self.assertTrue(self.fake_cv2.writer.released)


if __name__ == "__main__":
    unittest.main()
