#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ $(git branch --show-current) == main && -z $(git status --porcelain) ]]
git fetch --prune origin
[[ $(git rev-parse HEAD) == $(git rev-parse origin/main) ]]
paths=(detection violation reasoning)
tips=()
for i in 1 2 3; do
  tip=$(git rev-parse --verify "origin/feat/module-$i^{commit}")
  tips+=("$tip")
  base=$(git merge-base HEAD "$tip")
  scope="src/${paths[i-1]}/"
  git diff --quiet "$base" "$tip" -- . ":(exclude)$scope" || exit 2
  git diff --check "$base" "$tip"
  git --no-pager diff --no-ext-diff "$base" "$tip"
  read -rp "Reviewed module $i ($scope) $tip? Type yes: " answer
  [[ $answer == yes ]]
done
git switch -c "review/t06-$(date +%Y%m%d%H%M%S)"
for tip in "${tips[@]}"; do
  git merge --no-ff --no-edit "$tip"
done
bash scripts/check.sh full
[[ -z $(git status --porcelain) ]]
candidate=$(git rev-parse HEAD)
git switch main
git merge --ff-only "$candidate"
echo 'Local main only. Review git log before publishing.'
