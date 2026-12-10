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

_REDIR = re.compile(r"\d*>&\d*|&>")               # redirections, blanked before matching (`2>&1` is not a `&`)
# check.sh in command position: at the start, or after a separator or `(`, optionally run by bash/sh
_RUN = re.compile(r"(?:^|[;&|(\n])\s*(?:bash\s+|sh\s+)?[\w./-]*check\.sh\b")
_ARGS = r"[^;&|\n]*"                              # its arguments and (blanked) redirections
_COMMIT = re.compile(r"\bgit\s+(?:commit|push)\b")
_SET_E = re.compile(r"\bset\s+-[a-z]*e")
_PIPEFAIL = re.compile(r"\bset\s+(?:-[a-z]*\s+)*-[a-z]*o\s+pipefail\b")   # `set -o pipefail`, `set -euo pipefail`

ADVICE = ("Run it so its status gates the next step: `./scripts/check.sh > \"$CLAUDE_JOB_DIR/tmp/check.log\" "
          "2>&1 && git commit …`, then read the log's tail in a separate call (or add `set -o pipefail`). "
          "(Guard: scripts/hooks/guard_check_pipe.py; LESSONS.md 8)")


def decide(command: str) -> str | None:
    """The refusal message, or None to allow."""
    cmd = _REDIR.sub(" ", command)
    m = _RUN.search(cmd)
    if not m:
        return None
    rest = re.match(_ARGS + r"(.*)", cmd[m.end():], re.S).group(1)
    if re.match(r"\s*\|(?!\|)", rest):
        if not _PIPEFAIL.search(command):
            return ("check.sh's output is piped, so the pipe's last command sets the status and a red "
                    "check reads green. " + ADVICE)
        while re.match(r"\s*\|(?!\|)", rest):          # pipefail: the pipeline keeps check.sh's status
            rest = re.sub(r"^\s*\|" + _ARGS, "", rest, count=1)
    c = _COMMIT.search(rest)
    if c and not _SET_E.search(command):
        before = rest[:c.start()]
        # the commit must sit in check.sh's own && chain: && right after it, no ; newline || between
        if not before.lstrip().startswith("&&") or re.search(r";|\n|\|\|", before):
            return ("a git commit/push follows check.sh outside an `&&` chain starting at check.sh, so "
                    "the commit runs whatever the check said. " + ADVICE)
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
