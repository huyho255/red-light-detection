from pathlib import Path
import subprocess
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[3]


class FixtureIsolationTests(unittest.TestCase):
    def run_isolated(self, source: str) -> None:
        result = subprocess.run(
            [sys.executable, "-B", "-c", source],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_rule_fixtures_do_not_import_image_dependencies(self) -> None:
        self.run_isolated(
            """
import builtins
original_import = builtins.__import__

def guard(name, *args, **kwargs):
    if name.split(".")[0] in {"cv2", "numpy"}:
        raise AssertionError(f"unexpected image dependency {name}")
    return original_import(name, *args, **kwargs)

builtins.__import__ = guard
from src.reasoning.tests.fixtures import make_crossing, json_reply
from src.reasoning.rule_engine import baseline_decision, parse_context

assert baseline_decision(make_crossing()).verdict == "candidate"
assert parse_context(json_reply("none"))[0] == "none"
"""
        )

    def test_image_fixture_uses_system_temp_directory(self) -> None:
        self.run_isolated(
            """
import shutil
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

# No image library functionality is exercised when creating a temporary dir.
with patch.dict(sys.modules, {"cv2": ModuleType("cv2"), "numpy": ModuleType("numpy")}):
    from src.reasoning.tests.fixtures import make_image_dir

with tempfile.TemporaryDirectory() as tmp:
    with patch.object(tempfile, "tempdir", tmp):
        image_dir = make_image_dir()
    try:
        assert image_dir.parent == Path(tmp), image_dir
    finally:
        shutil.rmtree(image_dir)
"""
        )
