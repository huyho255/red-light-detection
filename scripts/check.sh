#!/usr/bin/env bash
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && ${1:-} != full ]]; then
  echo "Usage: bash scripts/check.sh [full]" >&2
  exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
if [[ ${1:-} == full ]]; then
  for module in detection violation reasoning; do
    suite="src/$module/tests"
    if [[ ! -f "$suite/__init__.py" ]] || ! compgen -G "$suite/test_*.py" >/dev/null; then
      echo "Missing test package: $suite" >&2
      exit 1
    fi
  done
fi
python -m unittest discover -v
if [[ ${1:-} == full ]]; then
  python -m unittest -v tests.system_check
fi
