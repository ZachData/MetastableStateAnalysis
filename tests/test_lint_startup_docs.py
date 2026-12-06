"""
tests/test_lint_startup_docs.py — tools/lint_repo.py rule 6, startup-doc-cap.

The rule must fire on an oversized or undated STATE.md, not only pass on the
real one; a cap that cannot fail is lesson 2 in LESSONS.md.
"""
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import lint_repo  # noqa: E402


def _run(tmp_path, monkeypatch, state: str | None, claude: str = "x\n"):
    monkeypatch.setattr(lint_repo, "ROOT", tmp_path)
    if state is not None:
        (tmp_path / "STATE.md").write_text(state, encoding="utf-8")
    (tmp_path / "CLAUDE.md").write_text(claude, encoding="utf-8")
    lint = lint_repo.Linter()
    lint_repo.rule_startup_doc_caps(lint)
    return [f.message for f in lint.findings]


GOOD = "# STATE\n\n**Last updated:** 2026-09-22 · cap\n"


def test_the_real_startup_docs_pass():
    lint = lint_repo.Linter()
    lint_repo.rule_startup_doc_caps(lint)
    assert lint.findings == []


def test_a_small_dated_state_passes(tmp_path, monkeypatch):
    assert _run(tmp_path, monkeypatch, GOOD) == []


def test_an_oversized_state_is_refused(tmp_path, monkeypatch):
    msgs = _run(tmp_path, monkeypatch, GOOD + "line\n" * 200)
    assert any("cap 150" in m for m in msgs)


def test_an_undated_state_is_refused(tmp_path, monkeypatch):
    msgs = _run(tmp_path, monkeypatch, "# STATE\n")
    assert any("Last updated" in m for m in msgs)


def test_a_missing_state_is_refused(tmp_path, monkeypatch):
    msgs = _run(tmp_path, monkeypatch, None)
    assert any("missing" in m for m in msgs)


def test_an_oversized_claude_md_is_refused(tmp_path, monkeypatch):
    msgs = _run(tmp_path, monkeypatch, GOOD, claude="x\n" * 121)
    assert any("cap 120" in m for m in msgs)


def test_a_state_with_few_long_lines_is_refused(tmp_path, monkeypatch):
    """2026-12-02: 150 lines and 212 KB passed the line cap; the byte cap must catch it."""
    msgs = _run(tmp_path, monkeypatch, GOOD + ("x" * 60_000) + "\n")
    assert any("cap 8800" in m for m in msgs)


def test_state_fits_the_start_hook():
    """#443: the hook prints STATE whole only under its 10,000-character cap, after ≈ 800 characters
    of its own header; the real STATE.md must stay under the lint's 8,800 bytes."""
    from pathlib import Path
    assert len((Path(__file__).resolve().parent.parent / "STATE.md").read_bytes()) <= 8_800


def test_an_oversized_claude_md_by_bytes_is_refused(tmp_path, monkeypatch):
    msgs = _run(tmp_path, monkeypatch, GOOD, claude="x" * 10_001)
    assert any("cap 10000" in m for m in msgs)
