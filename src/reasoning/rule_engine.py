import json

from src.contracts import Crossing, Decision

from .constants import (
    CODE_FENCE_PATTERN,
    CONTEXT_NONE,
    CONTEXT_VALUES,
    MAX_REASON_CHARS,
    RESPONSE_KEYS,
    SIGNAL_REASONS,
    SIGNAL_VERDICTS,
    VERDICT_CANDIDATE,
    VERDICT_REVIEW,
)


def baseline_decision(crossing: Crossing) -> Decision:
    """Decide from the signal colour alone, without the model."""
    verdict = SIGNAL_VERDICTS.get(crossing.signal)
    if verdict is None:
        raise ValueError(
            f"baseline_decision: unsupported signal {crossing.signal!r}"
        )
    reason = SIGNAL_REASONS[crossing.signal]
    return Decision(
        event_id=crossing.event_id,
        verdict=verdict,
        reason=reason,
        used_model=False,
    )


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("parse_context: duplicate JSON keys")
    return result


def parse_context(text: object) -> tuple[str, str]:
    """Return (context, reason) from strict JSON, optionally fenced."""
    if not isinstance(text, str):
        raise ValueError(
            f"parse_context: expected str, got {type(text).__name__}"
        )
    cleaned = text.strip()
    fence_match = CODE_FENCE_PATTERN.match(cleaned)
    if fence_match is not None:
        cleaned = fence_match.group(1).strip()
    try:
        # Never eval or execute model output; accept strict JSON data only.
        payload = json.loads(cleaned, object_pairs_hook=_unique_object)
    except json.JSONDecodeError as error:
        raise ValueError(f"parse_context: invalid JSON ({error.msg})") from error
    return _validate_context_payload(payload)


def _validate_context_payload(payload: object) -> tuple[str, str]:
    if not isinstance(payload, dict):
        raise ValueError(
            f"parse_context: expected JSON object, got {type(payload).__name__}"
        )
    if payload.keys() != RESPONSE_KEYS:
        raise ValueError(
            f"parse_context: expected keys {sorted(RESPONSE_KEYS)}, "
            f"got {sorted(payload)}"
        )
    context = payload["context"]
    if not isinstance(context, str) or context not in CONTEXT_VALUES:
        raise ValueError(
            f"parse_context: invalid context {context!r}; "
            f"expected one of {CONTEXT_VALUES}"
        )
    reason = payload["reason"]
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            f"parse_context: reason must be a non-empty str, got {reason!r}"
        )
    if "\x00" in reason:
        raise ValueError("parse_context: reason contains a NUL character")
    try:
        reason.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError("parse_context: reason is not valid Unicode") from error
    return context, " ".join(reason.split())[:MAX_REASON_CHARS]


def context_decision(crossing: Crossing, context: str, reason: str) -> Decision:
    """Send any visible justifying context to human review."""
    if context not in CONTEXT_VALUES:
        raise ValueError(
            f"context_decision: invalid context {context!r}"
        )
    verdict = VERDICT_CANDIDATE if context == CONTEXT_NONE else VERDICT_REVIEW
    summary = f"red signal; Gemma context '{context}': {reason}"
    return Decision(
        event_id=crossing.event_id,
        verdict=verdict,
        reason=summary,
        used_model=True,
    )


def fallback_decision(crossing: Crossing, cause: str) -> Decision:
    """Ask for human review when the model is unavailable."""
    # Filesystem errors may include undecodable path bytes represented as surrogates.
    cause = cause.encode("utf-8", errors="backslashreplace").decode("utf-8")
    # Some CSV readers silently truncate text at an embedded NUL.
    cause = cause.replace("\x00", "\\x00")
    cause = " ".join(cause.split())[:MAX_REASON_CHARS]
    summary = (
        f"red signal; Gemma review unavailable ({cause}); needs human review"
    )
    return Decision(
        event_id=crossing.event_id,
        verdict=VERDICT_REVIEW,
        reason=summary,
        used_model=False,
    )
