#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -v
if [[ ${1:-} == full ]]; then
  for module in detection violation reasoning; do
    test -n "$(find src/$module/tests -name 'test_*.py' -print -quit)"
    python -m unittest discover -s src/$module/tests -t . -v
  done
  python -m unittest -v tests.system_check
fi
