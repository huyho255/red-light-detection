from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from src.reasoning.gemma_model import load_evidence_images


class RgbEvidenceLoadTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_static_rgb_evidence_avoids_full_pixel_copy(self) -> None:
        for image_format in ("JPEG", "PNG"):
            with self.subTest(image_format=image_format):
                path = self.directory / f"frame.{image_format.lower()}"
                Image.new("RGB", (20, 20), (32, 64, 96)).save(path, image_format)
                original = path.read_bytes()
                with Image.open(path) as decoded:
                    expected = decoded.getpixel((0, 0))
                opened_files = []
                open_image = Image.open

                def record_file(*args, **kwargs):
                    source = open_image(*args, **kwargs)
                    opened_files.append(source.fp)
                    return source

                with (
                    patch.object(Image, "open", side_effect=record_file),
                    patch.object(
                        Image.Image, "copy",
                        side_effect=AssertionError("RGB evidence was copied"),
                    ),
                ):
                    image, = load_evidence_images((str(path),), (5, 5, 10, 10))
                self.assertTrue(all(file.closed for file in opened_files))
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.getpixel((0, 0)), expected)
                self.assertEqual(image.getpixel((5, 5)), (255, 0, 0))
                self.assertEqual(path.read_bytes(), original)
                self.assertIsNone(getattr(image, "fp", None))
                path.unlink()
                self.assertEqual(image.getpixel((0, 0)), expected)

    def test_non_rgb_and_animated_inputs_keep_first_frame_conversion(self) -> None:
        gray = self.directory / "gray.png"
        Image.new("L", (20, 20), 80).save(gray)
        rgba = self.directory / "rgba.png"
        Image.new("RGBA", (20, 20), (15, 40, 60, 100)).save(rgba)
        animated = self.directory / "animated.png"
        first = Image.new("RGB", (20, 20), (30, 60, 90))
        second = Image.new("RGB", (20, 20), (70, 80, 90))
        first.save(animated, save_all=True, append_images=[second])
        for path, expected in (
            (gray, (80, 80, 80)),
            (rgba, (15, 40, 60)),
            (animated, (30, 60, 90)),
        ):
            with self.subTest(path=path):
                image, = load_evidence_images((str(path),), (5, 5, 10, 10))
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.getpixel((0, 0)), expected)
                self.assertEqual(getattr(image, "n_frames", 1), 1)
