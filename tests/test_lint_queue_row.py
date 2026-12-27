"""tools/lint_repo.py rule 17, queue-row-answered: a queue row may not offer as open what a status page or a MATH
section has already answered (LESSONS.md 1: X10 and Q9's rank half offered to the user on 2026-12-27). Temp tree."""
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import lint_repo  # noqa: E402


def _run(tmp_path, monkeypatch, queue):
    monkeypatch.setattr(lint_repo, "ROOT", tmp_path)
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "t").mkdir(exist_ok=True)
    (tmp_path / "t" / "status-C.md").write_text("## C10 U2r on one page, Blocked 231's residuals (closed 2026-12-20)\n"
                                                "## Blocked 40, still waiting\n")
    (tmp_path / "MATH_X.md").write_text("## 16. Q10 for one head (2026-12-24; on paper)\n## 4. Q11 in the list\n")
    (tmp_path / "docs" / "EXTENDED_STATE.md").write_text(queue)
    lint = lint_repo.Linter()
    lint_repo.rule_queue_row_answered(lint)
    return [f.render() for f in lint.findings]


def test_a_row_on_a_closed_blocked_item_is_an_error(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, "| X10 | residuals | small | Blocked 231 (STATE) |\n")
    assert len(out) == 1 and "Blocked 231" in out[0]


def test_every_number_of_a_compact_list_is_read(tmp_path, monkeypatch):
    for row in ("Blocked 158, 231", "Blocked 229–233", "Blocked 40, 231, 7 (after x)"):
        out = _run(tmp_path, monkeypatch, f"| X10 | residuals | {row} |\n")
        assert len(out) == 1 and "Blocked 231" in out[0], row
    assert lint_repo._blocked_keys("Blocked 40, 3 seeds") == ["40"]


def test_still_open_on_an_answered_question_is_an_error(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, "| X16 | `MATH_X.md`. Still open: Q10, Q11 | roadmap |\n")
    assert len(out) == 1 and "Q10" in out[0]


def test_what_is_left_and_undated_headings_pass(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch,
               "| X16 | `MATH_X.md`. Still open: Q10 (after §16: the mean-field limit), Q11 | roadmap |\n"
               "| X10 | residuals | Blocked 231 (after U2r: seed 1) |\n"
               "| X12 | column | Blocked 40 |\n"
               "Blocked 231 is named in prose, outside a row.\n")
    assert out == []


def test_the_tree_passes():
    lint = lint_repo.Linter()
    lint_repo.rule_queue_row_answered(lint)
    assert [f.render() for f in lint.findings] == []
