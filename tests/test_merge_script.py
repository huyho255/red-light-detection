import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD_GIT = """
git() {
  case "$1" in
    branch) printf '%s\\n' main ;;
    status) ;;
    fetch) printf '%s\\n' "$PWD"; return 17 ;;
    *) return 99 ;;
  esac
}
export -f git
exec bash "$1"
"""


class MergeScriptTests(unittest.TestCase):
    def test_repository_root_is_selected_before_git_checks(self) -> None:
        result = subprocess.run(
            ["bash", "-c", RECORD_GIT, "merge", str(ROOT / "scripts" / "merge.sh")],
            cwd=ROOT / "src" / "detection",
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 17)
        self.assertEqual(result.stdout.strip(), str(ROOT))
