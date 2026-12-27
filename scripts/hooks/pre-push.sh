#!/usr/bin/env bash
# Refuse a push that would fail CI's first tier (LESSONS 5: red pushes on 09-24, 11-12 and 12-27). About 20 s.
# Install once:  ln -s ../../scripts/hooks/pre-push.sh .git/hooks/pre-push    Skip once:  --no-verify
cd "$(git rev-parse --show-toplevel)" || exit 1
# the lint reads the working tree, so it says nothing about the commits unless tracked files are clean
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "pre-push: tracked files are modified; the check would not be of what is sent. Commit or stash first." >&2
  exit 1
fi
if ! out=$(./scripts/check.sh lint 2>&1); then
  printf '%s\n' "$out" | grep -E "ERROR|STALE|FAIL|refus" | head -20 >&2
  echo "pre-push: the lint tier failed; nothing sent" >&2
  exit 1
fi
