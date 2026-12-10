"""The PreToolUse hook that refuses a command losing check.sh's exit status (the user's, 2026-12-10)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pure  # stdlib only

HOOK = Path(__file__).resolve().parents[1] / "scripts" / "hooks" / "guard_check_pipe.py"
sys.path.insert(0, str(HOOK.parent))
import guard_check_pipe as g  # noqa: E402

REFUSED = [
    "./scripts/check.sh | tail -5",
    "./scripts/check.sh 2>&1 | tail -20 && git commit -m x",
    "cd ../Mets-work && ./scripts/check.sh 2>&1 | tee /tmp/c.log",
    "./scripts/check.sh; git commit -qm x",
    "./scripts/check.sh 2>&1 > log; git add -A; git commit -m x",
    "./scripts/check.sh\ngit push",
    "./scripts/check.sh > log; tail log && git commit -m x",            # #478 review, finding 2
    "./scripts/check.sh; cd ../Mets-work && git commit -m x",
    "./scripts/check.sh || echo red; git push",
    "./scripts/check.sh && echo ok; git commit -m x",                     # CodeRabbit on #478
    "echo pipefail; ./scripts/check.sh 2>&1 | tail -3",
    "bash scripts/check.sh | tail",
]
ALLOWED = [
    "./scripts/check.sh",
    "./scripts/check.sh > $CLAUDE_JOB_DIR/tmp/check.log 2>&1 && git commit -qm x && git push",
    "./scripts/check.sh &> log && git commit -m x",
    "./scripts/check.sh || echo red",
    "set -o pipefail; ./scripts/check.sh 2>&1 | tail -5 && git commit -m x",
    "(./scripts/check.sh > log 2>&1; echo \"exit $?\" >> log); tail -5 log",
    "git log | head; grep check.sh CLAUDE.md",
    "ls scripts | grep check",
    "set -euo pipefail; ./scripts/check.sh; git commit -m x",
    "git fetch -q && ./scripts/check.sh > log 2>&1 && git add a && git commit -m x && git push",
    "grep check.sh LESSONS.md | wc -l",
    "grep -n 'check.sh' CLAUDE.md; git commit -m x",
]


@pytest.mark.parametrize("cmd", REFUSED)
def test_refuses(cmd):
    assert g.decide(cmd) is not None


@pytest.mark.parametrize("cmd", ALLOWED)
def test_allows(cmd):
    assert g.decide(cmd) is None


def run(event):
    p = subprocess.run([sys.executable, str(HOOK)], input=json.dumps(event), capture_output=True, text=True)
    assert p.returncode == 0
    return p.stdout


def test_hook_denies_through_stdin_and_fails_open():
    out = json.loads(run({"tool_name": "Bash", "tool_input": {"command": "./scripts/check.sh | tail"}}))
    assert out["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert run({"tool_name": "Bash", "tool_input": {"command": "./scripts/check.sh && git commit"}}) == ""
    assert run({"tool_name": "Read", "tool_input": {"file_path": "x"}}) == ""
    p = subprocess.run([sys.executable, str(HOOK)], input="not json", capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout == ""


def test_registered_in_settings():
    s = json.loads((HOOK.parents[2] / ".claude" / "settings.json").read_text())
    bash = [h for e in s["hooks"]["PreToolUse"] if e.get("matcher") == "Bash" for h in e["hooks"]]
    assert any("guard_check_pipe.py" in h["command"] for h in bash)
