"""tools/lint_repo.py rule 15, roadmap-row-status: a ROADMAP §8 row's second cell opens with its status, so a read cut
off at the row's head cannot take a closed unit for an open one (LESSONS.md 1, 2026-12-24). On a temp tree."""
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import lint_repo  # noqa: E402


def _run(tmp_path, monkeypatch, text):
    monkeypatch.setattr(lint_repo, "ROOT", tmp_path)
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "docs" / "ROADMAP.md").write_text(text)
    lint = lint_repo.Linter()
    lint_repo.rule_roadmap_row_status(lint)
    return [f.render() for f in lint.findings]


def test_a_row_without_a_leading_status_is_an_error(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, "## 8. Track C\n\n| # | paper | when |\n|---|---|---|\n"
                                      "| C9 | **the paper** left: U0, U1. **Status: closed 2026-11-26.** | closed |\n")
    assert len(out) == 1 and "C9" in out[0] and "roadmap-row-status" in out[0]


def test_the_three_statuses_pass_and_other_sections_are_not_read(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, "## 7. Track B\n| C1 | no status here | x |\n## 8. Track C\n"
                                      "| C1 | **Status: not opened.** a | x |\n"
                                      "| C2p | **Status: closed 2026-10-24.** b | x |\n"
                                      "| C4′ | **Status: open since 2026-12-23** (pilot). c | x |\n"
                                      "## 9. Order\n| C3 | nothing | x |\n")
    assert out == []


def test_the_real_roadmap_is_clean():
    lint = lint_repo.Linter()
    lint_repo.rule_roadmap_row_status(lint)
    assert lint.findings == []
