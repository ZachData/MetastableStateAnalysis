"""tools/lint_repo.py rule 14, written-commit-time: a "committed / pushed HH:MM" written beside a commit hash must
match git's committer time (LESSONS.md 1, 2026-12-16 and 12-17: guessed times, late by 7-23 min). Pure parsing, then
the rule on a throwaway repo with a fixed committer date."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import lint_repo  # noqa: E402


def test_parse_pairs_hash_and_time_both_orders():
    text = ("**Opened, pushed 09:42:17** (commit `0acbb386`)\n"
            "frozen and pushed at `3f91dad9`, 14:29:02, before output\n"
            "`c2eb9a7` committed 13:36:35 −05:00\n"
            "no hash, pushed 10:00\n"
            "`abcdef1` pushed 10:00 <!-- time: ok -->\n")
    got = lint_repo.written_commit_times(text)
    assert [(g[0], g[1], g[2]) for g in got] == [(1, "0acbb386", "pushed"), (2, "3f91dad9", "pushed"),
                                                (3, "c2eb9a7", "committed")]
    assert got[0][3:5] == (9 * 60 + 42, 17)
    assert got[2][5] == "-05:00"


def test_time_matches():
    c = 9 * 3600 + 42 * 60 + 16                          # commit at 09:42:16
    assert lint_repo.time_matches("committed", 9 * 60 + 42, None, c)
    assert not lint_repo.time_matches("committed", 9 * 60 + 43, None, c)
    assert lint_repo.time_matches("committed", 9 * 60 + 43, 0, c)          # 44 s later, seconds written
    assert lint_repo.time_matches("pushed", 9 * 60 + 42, 17, c)
    assert lint_repo.time_matches("pushed", 9 * 60 + 47, None, c)          # 5 min: the edge
    assert not lint_repo.time_matches("pushed", 9 * 60 + 49, None, c)      # 12-17's slip: 7 min late
    assert not lint_repo.time_matches("pushed", 9 * 60 + 40, None, c)      # before its commit
    assert lint_repo.time_matches("pushed", 0, None, 23 * 3600 + 55 * 60)  # wraps midnight


def _git(cwd, *args, env=None):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          env={**os.environ, **(env or {})}).stdout.strip()


def test_rule_flags_a_late_time_and_passes_the_right_one(tmp_path, monkeypatch):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.invalid")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "a.txt").write_text("x\n")
    _git(tmp_path, "add", "a.txt")
    when = "2026-12-17T09:33:10-06:00"
    _git(tmp_path, "commit", "-q", "-m", "c", env={"GIT_COMMITTER_DATE": when, "GIT_AUTHOR_DATE": when})
    h = _git(tmp_path, "rev-parse", "--short=8", "HEAD")
    (tmp_path / "doc.md").write_text(f"decisions recorded (`{h}`, pushed 09:40)\n"
                                     f"the commit `{h}` committed 09:33\n"
                                     f"a record `deadbee1` pushed 01:00\n")
    monkeypatch.setattr(lint_repo, "ROOT", tmp_path)
    lint = lint_repo.Linter()
    lint_repo.rule_written_commit_times(lint)
    out = [f.render() for f in lint.findings]
    # line 1 is 12-17's slip (pushed 09:40 for a 09:33 commit); line 2 is right; line 3's hash does not resolve
    assert len(out) == 1 and "doc.md:1" in out[0] and "written-commit-time" in out[0]
