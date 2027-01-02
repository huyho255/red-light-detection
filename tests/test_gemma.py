import unittest
from http.client import IncompleteRead
from unittest.mock import patch

from gemma import read_signal


class SignalTests(unittest.TestCase):
    def test_truncated_reply_becomes_inference_error(self) -> None:
        with patch("gemma.urlopen") as request:
            response = request.return_value.__enter__.return_value
            response.read.side_effect = IncompleteRead(b"{")
            with self.assertRaisesRegex(RuntimeError, "Ollama signal inference failed"):
                read_signal("http://localhost", "gemma", b"a", b"b", 1)

    def test_conflicting_duplicate_colors_cannot_trigger_red_alert(self) -> None:
        with patch("gemma.urlopen") as request:
            response = request.return_value.__enter__.return_value
            response.read.return_value = (
                b'{"done":true,"message":{"content":"{\\"before\\":\\"green\\",'
                b'\\"before\\":\\"red\\",\\"after\\":\\"red\\"}"}}'
            )
            with self.assertRaisesRegex(RuntimeError, "duplicate signal field"):
                read_signal("http://localhost", "gemma", b"a", b"b", 1)

    def test_model_error_preserves_diagnostic(self) -> None:
        with patch("gemma.urlopen") as request:
            request.return_value.__enter__.return_value.read.return_value = (
                b'{"error":"model unavailable"}'
            )
            with self.assertRaisesRegex(RuntimeError, "model unavailable"):
                read_signal("http://localhost", "gemma", b"a", b"b", 1)

    def test_unfinished_reply_is_not_a_signal(self) -> None:
        import json

        content = json.dumps({"before": "red", "after": "red"})
        reply = {"done": False, "message": {"content": content}}
        with patch("gemma.urlopen") as request:
            request.return_value.__enter__.return_value.read.return_value = json.dumps(reply)
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                read_signal("http://localhost", "gemma", b"a", b"b", 1)

    def test_invalid_endpoint_is_rejected_before_sending_images(self) -> None:
        with patch("gemma.urlopen") as request:
            for host in ("file:///tmp", "http://", "http://localhost?x=1"):
                with self.assertRaisesRegex(ValueError, "Ollama host"):
                    read_signal(host, "gemma", b"a", b"b", 1)
            request.assert_not_called()
