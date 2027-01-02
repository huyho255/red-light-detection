import subprocess
import unittest
from pathlib import Path

CHECK_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check.sh"
RECORD_PYTHON = 'python() { printf "%s\\n" "$*"; }; export -f python; exec bash "$@"'


class CheckScriptTests(unittest.TestCase):
    def run_check(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", "-c", RECORD_PYTHON, "check", str(CHECK_SCRIPT), *arguments],
            capture_output=True,
            text=True,
        )

    def test_invalid_arguments_do_not_silently_run_a_smaller_suite(self) -> None:
        for arguments in [("ful",), ("full", "extra"), ("",)]:
            with self.subTest(arguments=arguments):
                result = self.run_check(*arguments)
                self.assertEqual(result.returncode, 2)
                self.assertIn("Usage:", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_full_adds_the_system_suite_after_discovery(self) -> None:
        default = self.run_check()
        full = self.run_check("full")
        self.assertEqual(default.returncode, 0, default.stderr)
        self.assertEqual(full.returncode, 0, full.stderr)
        self.assertEqual(default.stdout.splitlines(), ["-m unittest discover -v"])
        self.assertEqual(full.stdout.splitlines(), [
            "-m unittest discover -v",
            "-m unittest -v tests.system_check",
        ])
