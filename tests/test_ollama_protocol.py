import json
import unittest
from base64 import b64decode
from unittest.mock import patch

from gemma import read_signal


class OllamaTests(unittest.TestCase):
    def setUp(self) -> None:
        mock = patch("gemma.urlopen")
        self.send = mock.start()
        self.addCleanup(mock.stop)
        self.response = self.send.return_value.__enter__.return_value
        self.colors = {"before": "yellow", "after": "unknown"}
        self.reply = {"message": {"content": json.dumps(self.colors)}, "done": True}

    def read(self, host: str = "http://localhost:11434/") -> dict[str, str]:
        self.response.read.return_value = json.dumps(self.reply).encode()
        return read_signal(host, "gemma", b"before", b"after", 2.5)

    def payload(self) -> dict:
        return json.loads(self.send.call_args.args[0].data)

    def test_ollama_request_keeps_crop_order(self) -> None:
        self.read()
        message, = self.payload()["messages"]
        self.assertEqual([b64decode(item) for item in message["images"]], [b"before", b"after"])

    def test_reverse_proxy_prefix_survives_chat_url_construction(self) -> None:
        self.read("https://localhost/proxy/")
        request = self.send.call_args.args[0]
        self.assertEqual(request.full_url, "https://localhost/proxy/api/chat")
        self.assertEqual(request.get_header("Content-type"), "application/json")

    def test_model_requests_nonstreaming_structured_colors(self) -> None:
        self.read()
        payload = self.payload()
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["model"], "gemma")
        self.assertEqual(set(payload["format"]["required"]), {"before", "after"})
        self.assertFalse(payload["format"]["additionalProperties"])

    def test_network_timeout_propagates_with_inference_context(self) -> None:
        self.send.side_effect = TimeoutError("timed out")
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            self.read()
        self.assertEqual(self.send.call_args.kwargs["timeout"], 2.5)

    def test_valid_unknown_is_preserved_without_guessing(self) -> None:
        self.assertEqual(self.read(), self.colors)
        self.send.return_value.__exit__.assert_called_once()

    def test_red_response_requires_an_explicit_completion_marker(self) -> None:
        self.reply["message"]["content"] = json.dumps({"before": "red", "after": "red"})
        self.reply.pop("done")
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.read()

    def test_token_limit_cannot_be_treated_as_a_complete_signal(self) -> None:
        self.reply["message"]["content"] = json.dumps({"before": "red", "after": "red"})
        self.reply["done_reason"] = "length"
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.read()

    def test_missing_or_extra_color_fields_are_rejected(self) -> None:
        for payload in ({"before": "red"}, {**self.colors, "confidence": 1}, []):
            self.reply["message"]["content"] = json.dumps(payload)
            with self.assertRaisesRegex(RuntimeError, "expected before and after"):
                self.read()

    def test_malformed_model_json_does_not_leak_a_partial_signal(self) -> None:
        self.reply["message"]["content"] = '{"before":"red",'
        with self.assertRaises(RuntimeError) as error:
            self.read()
        self.assertIsInstance(error.exception.__cause__, json.JSONDecodeError)

    def test_unsupported_signal_values_are_not_coerced(self) -> None:
        for value in ("RED", None, 0, ["red"]):
            self.reply["message"]["content"] = json.dumps({"before": value, "after": "red"})
            with self.assertRaisesRegex(RuntimeError, "unexpected signal color"):
                self.read()

    def test_duplicate_message_keys_in_outer_response(self) -> None:
        self.response.read.return_value = b'{"message":{},"message":{}}'
        with self.assertRaises(RuntimeError) as raised:
            read_signal("http://localhost", "gemma", b"a", b"b", 1)
        self.assertEqual(str(raised.exception), "Ollama signal inference failed: duplicate signal field")

    def test_invalid_ollama_port_before_upload(self) -> None:
        for port in ("abc", "70000", "-1"):
            with self.assertRaises(ValueError):
                self.read("http://localhost:" + port)
        self.send.assert_not_called()
