import logging
import os
import sys

from src.contracts import Config, Crossing, Decision, Evidence

from .constants import (
    CONFIG_DEVICE,
    CONFIG_MAX_NEW_TOKENS,
    CONFIG_MODEL_ID,
    CONFIG_TIMEOUT,
    CONFIG_USE_GEMMA,
    DEFAULT_DEVICE,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MODEL_ID,
    DEFAULT_TIMEOUT_S,
    DEFAULT_USE_GEMMA,
    SIGNAL_RED,
    SIGNAL_VERDICTS,
)
from .gemma_model import GemmaModel, GemmaSettings
from .rule_engine import (
    baseline_decision,
    context_decision,
    fallback_decision,
    parse_context,
)

logger = logging.getLogger(__name__)
REVIEW_FAILURES = (
    ImportError,
    OSError,
    RuntimeError,
    MemoryError,
    TimeoutError,
    ValueError,
)


def _require_config_dict(config: object) -> Config:
    if not isinstance(config, dict):
        raise TypeError(
            f"Reviewer: config must be dict, got {type(config).__name__}"
        )
    return config


def read_use_gemma(config: Config) -> bool:
    validated = _require_config_dict(config)
    value = validated.get(CONFIG_USE_GEMMA, DEFAULT_USE_GEMMA)
    if not isinstance(value, bool):
        raise TypeError(
            f"read_use_gemma: {CONFIG_USE_GEMMA} must be bool, "
            f"got {type(value).__name__}"
        )
    return value


def _read_non_empty_str(config: Config, key: str, default: str) -> str:
    value = config.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"read_gemma_settings: {key} must be non-empty str, got {value!r}"
        )
    return value.strip()


def _read_positive_int(config: Config, key: str, default: int) -> int:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"read_gemma_settings: {key} must be positive int, got {value!r}"
        )
    return value


def _read_positive_number(config: Config, key: str, default: float) -> float:
    value = config.get(key, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 < value <= sys.float_info.max
    ):
        raise ValueError(
            f"read_gemma_settings: {key} must be positive number, got {value!r}"
        )
    return float(value)


def read_gemma_settings(config: Config) -> GemmaSettings:
    validated = _require_config_dict(config)
    return GemmaSettings(
        model_id=_read_non_empty_str(validated, CONFIG_MODEL_ID, DEFAULT_MODEL_ID),
        device=_read_non_empty_str(validated, CONFIG_DEVICE, DEFAULT_DEVICE),
        max_new_tokens=_read_positive_int(
            validated, CONFIG_MAX_NEW_TOKENS, DEFAULT_MAX_NEW_TOKENS
        ),
        timeout_s=_read_positive_number(
            validated, CONFIG_TIMEOUT, DEFAULT_TIMEOUT_S
        ),
    )


def validate_evidence(evidence: object) -> Evidence:
    if not isinstance(evidence, Evidence):
        raise TypeError(
            f"Reviewer.evaluate: expected Evidence, got {type(evidence).__name__}"
        )
    if not isinstance(evidence.crossing, Crossing):
        raise TypeError(
            "Reviewer.evaluate: expected Crossing, "
            f"got {type(evidence.crossing).__name__}"
        )
    if evidence.crossing.signal not in SIGNAL_VERDICTS:
        raise ValueError(
            "Reviewer.evaluate: unsupported signal "
            f"{evidence.crossing.signal!r}"
        )
    if not isinstance(evidence.images, tuple):
        raise TypeError(
            "Reviewer.evaluate: images must be tuple, "
            f"got {type(evidence.images).__name__}"
        )
    for item in evidence.images:
        if not isinstance(item, (str, os.PathLike)):
            raise TypeError(
                "Reviewer.evaluate: image path must be str or PathLike, "
                f"got {type(item).__name__}"
            )
    return evidence


class Reviewer:
    """Review crossings, consulting Gemma only for red signals."""

    def __init__(self, config: Config) -> None:
        self._is_gemma_enabled = read_use_gemma(config)
        # The shared detector device may use a numeric GPU index.
        # Only validate the optional Gemma settings when Gemma is enabled.
        self._settings = read_gemma_settings(config if self._is_gemma_enabled else {})
        self._model: GemmaModel | None = None

    def evaluate(self, evidence: Evidence) -> Decision:
        validated = validate_evidence(evidence)
        if not self._is_gemma_enabled or validated.crossing.signal != SIGNAL_RED:
            return baseline_decision(validated.crossing)
        return self._review_with_gemma(validated)

    def _review_with_gemma(self, evidence: Evidence) -> Decision:
        crossing = evidence.crossing
        image_paths = tuple(os.fsdecode(path) for path in evidence.images)
        try:
            raw_text = self._get_model().generate(image_paths, crossing.track.bbox)
            context, reason = parse_context(raw_text)
        except REVIEW_FAILURES as error:
            cause = f"{type(error).__name__}: {error}"
            logger.warning(
                "Reviewer: Gemma fallback for %s: %s",
                crossing.event_id,
                cause,
            )
            return fallback_decision(crossing, cause)
        return context_decision(crossing, context, reason)

    def _get_model(self) -> GemmaModel:
        if self._model is None:
            self._model = GemmaModel(self._settings)
        return self._model
