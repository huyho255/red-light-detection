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
