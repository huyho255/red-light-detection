"""Read the configured signal in two evidence crops using Ollama."""

from base64 import b64encode
from http.client import HTTPException
import json
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

COLORS = ("red", "yellow", "green", "unknown")
SCHEMA = {
    "type": "object",
    "properties": {
        "before": {"type": "string", "enum": COLORS},
        "after": {"type": "string", "enum": COLORS},
    },
    "required": ["before", "after"],
    "additionalProperties": False,
}


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate signal field")
    return fields


def ollama_chat_url(host: str) -> str:
    endpoint = urlsplit(host)
    if (
        endpoint.scheme not in ("http", "https") or not endpoint.hostname
        or endpoint.query or endpoint.fragment or endpoint.port == 0
    ):
        raise ValueError("invalid Ollama host")
    return f"{host.rstrip('/')}/api/chat"


def read_signal(
    host: str, model: str, before: bytes, after: bytes, timeout: float
) -> dict[str, str]:
    url = ollama_chat_url(host)
    prompt = (
        "The two images are chronological crops of one traffic signal. "
        "Read the illuminated vehicle signal in each image independently. "
        "Use unknown if the active lamp is unclear, the signal is off, "
        "or several lights or arrow signals make the color ambiguous. "
        "Return the first image as before and the second as after."
    )
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "format": SCHEMA,
        "options": {"temperature": 0, "num_predict": 128},
        "messages": [{
            "role": "user",
            "content": prompt,
            "images": [b64encode(image).decode("ascii") for image in (before, after)],
        }],
    }
    request = Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            reply = json.load(response, object_pairs_hook=_unique_fields)
            if isinstance(reply, dict) and reply.get("error"):
                raise ValueError(reply["error"])
            if isinstance(reply, dict) and (
                reply.get("done", True) is not True or reply.get("done_reason") == "length"
            ):
                raise ValueError("incomplete Ollama response")
            content = reply["message"]["content"]
        signal = json.loads(content, object_pairs_hook=_unique_fields)
        if not isinstance(signal, dict) or set(signal) != {"before", "after"}:
            raise ValueError("expected before and after")
        if any(color not in COLORS for color in signal.values()):
            raise ValueError("unexpected signal color")
        return signal
    except (OSError, HTTPException, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"Ollama signal inference failed: {exc}") from exc
