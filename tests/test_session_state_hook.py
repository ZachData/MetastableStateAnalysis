"""The SessionStart hook prints origin/main's STATE.md, not the tree's (LESSONS 1)."""
import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.pure  # git and bash only

HOOK = Path(__file__).resolve().parents[1] / "scripts" / "hooks" / "session_state.sh"


def git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repos(tmp_path, monkeypatch):
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    origin, up, tree = tmp_path / "origin.git", tmp_path / "up", tmp_path / "tree"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    git(tmp_path, "clone", "-q", str(origin), str(up))
    (up / "STATE.md").write_text("old state\n")
    git(up, "add", "STATE.md"); git(up, "commit", "-qm", "old"); git(up, "push", "-q", "origin", "HEAD:main")
    git(tmp_path, "clone", "-q", str(origin), str(tree))
    (up / "STATE.md").write_text("new state\n")
    git(up, "commit", "-qam", "new"); git(up, "push", "-q", "origin", "HEAD:main")
    git(up, "switch", "-qc", "pr")
    (up / "STATE.md").write_text("branch state\n")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2000-01-01T00:00:00")   # older than main's STATE, however slow the box
    git(up, "commit", "-qam", "pr state"); git(up, "push", "-q", "origin", "pr")
    monkeypatch.delenv("GIT_COMMITTER_DATE")
    git(up, "switch", "-qc", "merged", "main")
    (up / "m.txt").write_text("m\n")
    git(up, "add", "m.txt"); git(up, "commit", "-qm", "m1"); git(up, "push", "-q", "origin", "merged")
    git(up, "switch", "-q", "main")
    git(up, "merge", "-q", "--no-ff", "-m", "Merge pull request #9 from someone/merged", "merged")
    git(up, "push", "-q", "origin", "main")
    git(up, "switch", "-q", "merged")
    (up / "m.txt").write_text("late\n")
    git(up, "commit", "-qam", "late freeze"); git(up, "push", "-q", "origin", "merged")
    git(up, "switch", "-qc", "other", "main")
    (up / "x.txt").write_text("x\n")
    git(up, "add", "x.txt"); git(up, "commit", "-qm", "no state"); git(up, "push", "-q", "origin", "other")
    return tree


def run(tree):
    env = dict(os.environ, CLAUDE_PROJECT_DIR=str(tree))
    return subprocess.run(["bash", str(HOOK)], env=env, capture_output=True, text=True, check=True).stdout


def test_prints_origin_main_state_with_provenance_first(repos):
    out = run(repos)
    head, _, body = out.partition("\n\n")
    assert body.strip() == "new state"          # origin/main's, not the tree's "old state"
    assert "fetched now" in head and "NOT ./STATE.md" in head
    assert "3 commits behind origin/main" in head
    assert "MERGED WITHOUT ITS TIP: origin/merged" in head and "1 of its commits" in head
    assert "in flight, not on main (proposals, not state): other pr" in head
    assert "MERGED WITHOUT ITS TIP: origin/pr" not in head


def test_failed_fetch_with_stale_origin_main(repos):
    git(repos, "remote", "set-url", "origin", str(repos.parent / "gone.git"))
    head, _, body = run(repos).partition("\n\n")
    assert "FETCH FAILED" in head and "is as old as the last fetch" in head
    assert body.strip() == "old state"          # the last-fetched origin/main, said to be old


def test_falls_back_to_tree_without_origin(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "STATE.md").write_text("local only\n")
    out = run(tmp_path)
    assert "FETCH FAILED" in out and "the working tree" in out
    assert "commits behind" not in out
    assert out.rstrip().endswith("local only")


# ---- the digest (STATE Blocked 196 (ii) (b), the user's, 2026-12-02)

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("state_digest", HOOK.parent / "state_digest.py")
sd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sd)

STATE = """# STATE
**Last updated:** today

## What this is
one line

## Now
| a | b |

## Blocked on the user
1. *(Cleared 2026-09-24; kept so the numbers stay stable.)* a guard.
2. **Open item.** yours.
39. *(Decided (a).)* **Still yours:** a remnant. · 40. *(Decided (b).)* done. · 41. **Open too.**
158. *(Decided (a).)* gone · 163. *(Closed.)* gone

## Open PRs and branches
#1 open

## Where things stand
long

## Map
| need | file |
"""


def test_digest_keeps_now_open_blocked_and_prs_and_names_the_rest():
    out = sd.digest(STATE, whole_if_fits=False)
    assert "## Now" in out and "## Open PRs and branches" in out and "## What this is" in out
    assert "2. **Open item.**" in out and "41. **Open too.**" in out
    assert "39. *(Decided (a).)* **Still yours:** a remnant." in out          # a remnant keeps it
    for gone in ("1. *(Cleared", "40. *(Decided (b)", "158.", "163."):
        assert gone not in out
    assert "## Where things stand" not in out and "long" not in out
    assert "4 decided Blocked items dropped" in out and "Where things stand; Map" in out


def test_digest_cuts_long_lines_to_fit_its_budget():
    long = STATE.replace("2. **Open item.** yours.", "2. **Open item.** " + "x" * 2000)
    out = sd.digest(long, budget=900)                                    # too long to print whole
    assert len(out) <= 900 and "2. **Open item.** x" in out and " …" in out and "long lines cut" in out
    assert len(sd.digest(long, budget=900, reserve=200)) <= 700        # the hook's own lines count


def test_digest_names_a_missing_kept_section_and_bold_numbered_items():
    renamed = STATE.replace("## Now", "## Current").replace("2. **Open item.** yours.",
                                                             "2. **Open item.** yours. · **10.** *(Decided.)* gone")
    out = sd.digest(renamed, whole_if_fits=False)
    assert out.startswith("[session_state] digest: kept section(s) not found") and "Now" in out.splitlines()[0]
    assert "**10.**" not in out and "2. **Open item.** yours." in out


def test_the_real_state_digest_fits_the_hook_cap():
    real = (HOOK.parents[2] / "STATE.md").read_text()
    assert len(sd.digest(real, reserve=1000)) <= sd.BUDGET - 1000


def test_digest_passes_through_text_without_state_sections():
    assert sd.digest("new state\n") == "new state\n"


def test_the_hook_prints_the_digest(repos, tmp_path):
    up = tmp_path / "up"
    git(up, "switch", "-q", "main")
    (up / "STATE.md").write_text(STATE)
    git(up, "commit", "-qam", "sections"); git(up, "push", "-q", "origin", "HEAD:main")
    out = run(repos)                                   # small enough: printed whole (the user's, 2026-12-10)
    assert "41. **Open too.**" in out and "158." in out and "## Map" in out and "whole STATE.md" in out
    (up / "STATE.md").write_text(STATE.replace("## Map", "## Map\n" + "padding line\n" * 900))
    git(up, "commit", "-qam", "long"); git(up, "push", "-q", "origin", "HEAD:main")
    out = run(repos)                                   # over the cap: the digest, as #424
    assert "41. **Open too.**" in out and "158." not in out and "decided Blocked items dropped" in out


def test_whole_if_fits_counts_the_hooks_own_lines():
    out = sd.digest(STATE)
    assert out.startswith(STATE.rstrip()) and "whole STATE.md" in out.splitlines()[-1]
    assert "whole STATE.md" not in sd.digest(STATE, budget=len(STATE) + 200, reserve=150)


def test_prints_a_newer_unmerged_state_and_says_so(repos, monkeypatch):
    up = repos.parent / "up"
    git(up, "switch", "-qc", "ahead", "main")
    (up / "STATE.md").write_text("ahead state\n")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2030-01-01T00:00:00")
    git(up, "commit", "-qam", "ahead"); git(up, "push", "-q", "origin", "ahead")
    head, _, body = run(repos).partition("\n\n")
    assert body.strip() == "ahead state"
    assert "origin/ahead" in head and "UNMERGED" in head


def test_a_merged_branch_used_again_counts(repos, monkeypatch):
    up = repos.parent / "up"
    git(up, "switch", "-q", "merged")
    (up / "STATE.md").write_text("reused state\n")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2030-01-01T00:00:00")
    git(up, "commit", "-qam", "reused"); git(up, "push", "-q", "origin", "merged")
    head, _, body = run(repos).partition("\n\n")
    assert body.strip() == "reused state" and "origin/merged" in head


def test_flags_a_state_change_the_printed_one_lacks(repos, monkeypatch):
    up = repos.parent / "up"
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2090-01-01T00:00:00")   # newer than main's, however fast the box
    for name in ("fork_a", "fork_b"):
        git(up, "switch", "-qc", name, "main")
        (up / "STATE.md").write_text(f"{name} state\n")
        git(up, "commit", "-qam", name); git(up, "push", "-q", "origin", name)
    out = run(repos)
    flagged = [l for l in out.splitlines() if "DIVERGED STATE" in l]
    assert len(flagged) == 1                    # the one not printed; "pr" is older than main's and is not a candidate
    lost = "fork_a" if "fork_b state" in out else "fork_b"
    assert f"origin/{lost} changed STATE.md" in flagged[0]


def test_a_branch_built_on_the_other_is_not_flagged(repos, monkeypatch):
    up = repos.parent / "up"
    for name, start, year in (("first", "main", 2090), ("second", "first", 2091)):
        monkeypatch.setenv("GIT_COMMITTER_DATE", f"{year}-01-01T00:00:00")
        git(up, "switch", "-qc", name, start)
        (up / "STATE.md").write_text(f"{name} state\n")
        git(up, "commit", "-qam", name); git(up, "push", "-q", "origin", name)
    out = run(repos)
    assert "second state" in out and "DIVERGED" not in out
