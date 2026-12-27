#!/usr/bin/env bash
# Refuse a push that would fail CI's first tier (LESSONS 5: red pushes on 09-24, 11-12 and 12-27). About 20 s.
# Install once:  ln -s ../../scripts/hooks/pre-push.sh .git/hooks/pre-push    Skip once:  --no-verify
cd "$(git rev-parse --show-toplevel)" || exit 1
# git names what is being pushed on stdin; only HEAD's commit is what the lint below reads
while read -r local_ref local_sha _remote_ref _remote_sha; do
  case "$local_sha" in *[!0]*) ;; *) continue ;; esac            # all zeros: a deletion, nothing to lint
  if [ "$(git rev-parse --verify -q "$local_sha^{commit}")" != "$(git rev-parse HEAD)" ]; then
    echo "pre-push: $local_ref is not HEAD, so the check would not be of what is sent. Check it out first." >&2
    exit 1
  fi
done
# the lint reads the working tree, so it says nothing about the commits unless tracked files are clean
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "pre-push: tracked files are modified; the check would not be of what is sent. Commit or stash first." >&2
  exit 1
fi
if ! out=$(LINT_COMMITTED_ONLY=1 ./scripts/check.sh lint 2>&1); then
  printf '%s\n' "$out" | grep -E "ERROR|STALE|FAIL|refus" | head -20 >&2
  echo "pre-push: the lint tier failed; nothing sent" >&2
  exit 1
fi
