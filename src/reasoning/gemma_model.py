from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any
import warnings

from .constants import (
    GEMMA_PROMPT,
    MARK_COLOR,
    MARK_WIDTH,
    MAX_EVIDENCE_IMAGES,
    MIN_EVIDENCE_IMAGES,
)

Bbox = tuple[float, float, float, float]


class EvidenceImageError(ValueError):
    """Raised when evidence image inputs are missing, excessive, or corrupt."""


@dataclass(frozen=True)
class GemmaSettings:
    """Runtime options for local Gemma inference."""

    model_id: str
    device: str
    max_new_tokens: int
    timeout_s: float


def load_evidence_images(paths: tuple[str, ...], bbox: Bbox) -> list[Any]:
    count = len(paths)
    if not MIN_EVIDENCE_IMAGES <= count <= MAX_EVIDENCE_IMAGES:
        raise EvidenceImageError(
            f"load_evidence_images: expected {MIN_EVIDENCE_IMAGES}-"
            f"{MAX_EVIDENCE_IMAGES} images, got {count}"
        )
    if count == 1:
        image = _open_rgb_image(paths[0])
        if not _box_fits_frame(image, bbox):
            raise EvidenceImageError(f"crossing bbox outside evidence frame: {bbox}")
        return [_mark_vehicle(image, bbox)]
    return [_mark_vehicle(_open_rgb_image(path), bbox) for path in paths]


def _box_fits_frame(image: Any, bbox: Bbox) -> bool:
    # Only the crossing image can be checked against the v1 crossing bbox.
    width, height = image.size
    left, top, right, bottom = bbox
    return 0 <= left < right <= width and 0 <= top < bottom <= height


def _open_rgb_image(path_text: str) -> Any:
    image_path = Path(path_text)
    if not image_path.is_file():
        raise EvidenceImageError(f"evidence image missing: {path_text}")
    from PIL import Image

    try:
        with warnings.catch_warnings():
            # Reject oversized images before allocating their decoded pixels.
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(image_path) as source:
                # Static RGB evidence already decodes into mutable pixel storage.
                # Closing the file does not release those loaded pixels.
                if (
                    source.mode == "RGB"
                    and source.format in ("JPEG", "PNG")
                    and getattr(source, "n_frames", 1) == 1
                ):
                    source.load()
                    return source
                return source.convert("RGB")
    except (
        OSError, Image.DecompressionBombError, Image.DecompressionBombWarning
    ) as error:
        raise EvidenceImageError(
            f"evidence image unreadable: {path_text}"
        ) from error


def _clamp(value: float, low: int, high: int) -> int:
    return max(low, min(high, int(round(value))))


def _mark_vehicle(image: Any, bbox: Bbox) -> Any:
    from PIL import ImageDraw

    if not all(math.isfinite(value) for value in bbox):
        raise EvidenceImageError(f"evidence bbox is not finite: {bbox}")
    width, height = image.size
    left = _clamp(bbox[0], 0, width - 1)
    top = _clamp(bbox[1], 0, height - 1)
    right = _clamp(bbox[2], left, width - 1)
    bottom = _clamp(bbox[3], top, height - 1)
    drawer = ImageDraw.Draw(image)
    drawer.rectangle((left, top, right, bottom), outline=MARK_COLOR, width=MARK_WIDTH)
    return image


def _build_messages(images: list[Any]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [
        {"type": "image", "image": image} for image in images
    ]
    content.append({"type": "text", "text": GEMMA_PROMPT})
    return [{"role": "user", "content": content}]


class GemmaModel:
    """Load Gemma on first use and generate one reply per event."""

    def __init__(self, settings: GemmaSettings) -> None:
        self._settings = settings
        self._backend: tuple[Any, Any] | None = None
        self._import_error: str | None = None

    def generate(self, image_paths: tuple[str, ...], bbox: Bbox) -> str:
        # Validate and read images before lazy-loading weights to fail fast.
        images = load_evidence_images(image_paths, bbox)
        try:
            return self._run(images, self._ensure_loaded())
        except (AttributeError, TypeError) as error:
            # Optional Transformers releases can expose incompatible model APIs.
            raise RuntimeError(
                f"Gemma backend API mismatch ({type(error).__name__}): {error}"
            ) from error

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._import_error is not None:
            raise ImportError(self._import_error)
        if self._backend is None:
            try:
                self._backend = self._load_backend()
            except ImportError as error:
                self._import_error = str(error)
                raise
        return self._backend

    def _load_backend(self) -> tuple[Any, Any]:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(self._settings.model_id)
        model = AutoModelForImageTextToText.from_pretrained(
            self._settings.model_id,
            dtype="auto",
            device_map=self._settings.device,
        )
        model.eval()
        return processor, model

    def _run(self, images: list[Any], backend: tuple[Any, Any]) -> str:
        import torch

        processor, model = backend
        messages = _build_messages(images)
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device, dtype=model.dtype)
        prompt_length = inputs["input_ids"].shape[-1]
        started_at = time.monotonic()
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=self._settings.max_new_tokens,
                do_sample=False,
                max_time=self._settings.timeout_s,
            )
        elapsed_s = time.monotonic() - started_at
        if elapsed_s >= self._settings.timeout_s:
            raise TimeoutError(
                f"GemmaModel._run: generation exceeded {self._settings.timeout_s}s"
            )
        generated_ids = output_ids[0][prompt_length:]
        return str(processor.decode(generated_ids, skip_special_tokens=True))
