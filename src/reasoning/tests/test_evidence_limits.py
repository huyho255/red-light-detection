from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from src.reasoning.gemma_model import EvidenceImageError, load_evidence_images


class EvidenceLimitTests(unittest.TestCase):
    def test_oversized_image_warning_rejects_before_decoding(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "large.png"
            Image.new("RGB", (12, 12)).save(path)
            with (
                patch.object(Image, "MAX_IMAGE_PIXELS", 100),
                patch.object(
                    Image.Image, "convert",
                    side_effect=AssertionError("oversized image was decoded"),
                ) as convert,
                self.assertRaises(EvidenceImageError),
            ):
                load_evidence_images((str(path),), (1, 1, 6, 6))
            convert.assert_not_called()

    def test_image_below_pixel_limit_is_still_loaded(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "normal.png"
            Image.new("RGB", (10, 10)).save(path)
            with patch.object(Image, "MAX_IMAGE_PIXELS", 100):
                images = load_evidence_images((str(path),), (1, 1, 6, 6))
            self.assertEqual(len(images), 1)
            self.assertEqual(images[0].size, (10, 10))
