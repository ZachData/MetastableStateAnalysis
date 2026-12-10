#!/usr/bin/env python3
"""
PreToolUse hook on Bash: refuse a command that loses `check.sh`'s exit status.

`./scripts/check.sh | tail` reports `tail`'s status, so a red check reads as
green and the commit after it goes through; `check.sh; git commit` commits
whatever the check said. Both committed red work four times (`LESSONS.md` 8).
The rule lived in prose (`CLAUDE.md`, STATE's Hazards); the user chose a hook
(2026-12-10, STATE "check.sh | tail").

Refused:
- `check.sh` piped into anything (`check.sh | tail`, `check.sh 2>&1 | tee x`),
  unless the command sets `pipefail` (then the pipe keeps the status);
- any `git commit` / `git push` after `check.sh` unless the separator right after
  `check.sh` and its redirections is `&&` (so `check.sh; git commit`,
  `check.sh > log; tail log && git commit` and `check.sh || x; git push` are refused:
  /challenge-pr on #478, finding 2), unless the command sets `-e` (`set -e`, `set -euo …`).
Allowed: `check.sh > log 2>&1 && git commit …`, `check.sh` alone or with `;` and
no commit after it, and any command that does not run `check.sh`.

Registered in `.claude/settings.json` under hooks.PreToolUse, matcher "Bash".
Fails open on bad input. Stdlib only.
"""
from __future__ import annotations

import json
import re
import sys

_RUN = r"check\.sh\b"
# check.sh's own arguments and redirections: no command separator, but `2>&1`, `>&2`, `&>` allowed
_ARGS = r"(?:\d*>&\d*|&>|[^;&|\n])*"            # redirections first, so `2>&1` is one token
# check.sh, its arguments, then a single '|'
_PIPE = re.compile(_RUN + _ARGS + r"\|(?!\|)")
# check.sh and its arguments; what follows them; and a git commit / push anywhere after
_AFTER = re.compile(_RUN + _ARGS + r"(.*)", re.S)
_COMMIT = re.compile(r"\bgit\s+(?:commit|push)\b")
_SET_E = re.compile(r"\bset\s+-[a-z]*e")

ADVICE = ("Run it so its status gates the next step: `./scripts/check.sh > \"$CLAUDE_JOB_DIR/tmp/check.log\" "
          "2>&1 && git commit …`, then read the log's tail in a separate call (or add `set -o pipefail`). "
          "(Guard: scripts/hooks/guard_check_pipe.py; LESSONS.md 8)")


def decide(command: str) -> str | None:
    """The refusal message, or None to allow."""
    if not re.search(_RUN, command):
        return None
    if _PIPE.search(command) and "pipefail" not in command:
        return "check.sh's output is piped, so the pipe's last command sets the status and a red check reads green. " + ADVICE
    m = _AFTER.search(command)
    rest = m.group(1) if m else ""
    if "pipefail" in command:                     # the pipeline keeps check.sh's status: skip its stages
        while re.match(r"\s*\|(?!\|)", rest):
            rest = re.sub(r"^\s*\|" + _ARGS, "", rest, count=1)
    if m and _COMMIT.search(rest) and not rest.lstrip().startswith("&&") \
            and not _SET_E.search(command):
        return ("a git commit/push follows check.sh without `&&` right after it, so the commit runs "
                "whatever the check said. " + ADVICE)
    return None


def main() -> int:
    try:
        event = json.load(sys.stdin)
        if event.get("tool_name") != "Bash":
            return 0
        reason = decide(str((event.get("tool_input") or {}).get("command") or ""))
    except Exception:
        return 0
    if reason:
        json.dump({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }}, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
