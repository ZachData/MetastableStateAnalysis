#!/usr/bin/env bash
# Refuse a push that would fail CI's first tier (LESSONS 5: red pushes on 09-24, 11-12 and 12-27). About 20 s.
# Install once:  ln -s ../../scripts/hooks/pre-push.sh .git/hooks/pre-push    Skip once:  --no-verify
cd "$(git rev-parse --show-toplevel)" || exit 1
if ! out=$(./scripts/check.sh lint 2>&1); then
  printf '%s\n' "$out" | grep -E "ERROR|STALE|FAIL|refus" | head -20 >&2
  echo "pre-push: the lint tier failed; nothing sent" >&2
  exit 1
fi
