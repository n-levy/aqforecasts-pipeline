#!/usr/bin/env bash
# Publish the recent records (manifests, proofs, scores, board) to the "records"
# branch of this repository.  Called by lock-day.yml and score.yml after their
# main steps; needs "contents: write" and the R2 environment.  Usage:
#   .github/publish_records.sh [--dry-run]
set -euo pipefail

git config --global user.name "aqforecasts-pipeline"
git config --global user.email "41898282+github-actions[bot]@users.noreply.github.com"

rm -rf records .publish_tmp
if git fetch --depth 1 origin records 2>/dev/null; then
  git worktree add records FETCH_HEAD
  git -C records checkout -B records
else
  git worktree add --detach records HEAD
  git -C records checkout --orphan records
  git -C records rm -rfq .
fi

set +e
python -m eaqf.publish --repo records "$@"
code=$?
set -e

cd records
git add -A
if git diff --cached --quiet; then
  echo "records: nothing new"
else
  git commit -qm "Records $(date -u +%Y-%m-%dT%H:%MZ)"
  pushed=0
  for i in 1 2 3; do
    if git push origin HEAD:records; then pushed=1; break; fi
    sleep $((i * 5))
    git fetch --depth 5 origin records && git rebase FETCH_HEAD
  done
  if [ $pushed -ne 1 ]; then echo "::warning::records: push failed"; exit 1; fi
  echo "records: pushed $(git rev-parse --short HEAD)"
fi
exit $code
