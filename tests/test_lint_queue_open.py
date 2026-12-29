"""tools/lint_repo.py rules 18 and 19: the queue holds open work only, and a result page names the rows it closes
(LESSONS.md 1: the user's 2026-12-29 report that finished work kept being offered as open). Temp tree."""
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import lint_repo  # noqa: E402


def _run(tmp_path, monkeypatch, rule, queue, status=""):
    monkeypatch.setattr(lint_repo, "ROOT", tmp_path)
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "t").mkdir(exist_ok=True)
    (tmp_path / "docs" / "EXTENDED_STATE.md").write_text(queue)
    (tmp_path / "t" / "status-C.md").write_text(status)
    lint = lint_repo.Linter()
    rule(lint)
    return [f.render() for f in lint.findings]


@pytest.mark.parametrize("row", [
    "| X13 | (d) done 12-23; open: (g) |", "| X1 | ~~the span~~ |", "Still open; X5 is closed.",
    "- 220. answered", "| X2 | the ablation, Dropped at the close |", "| X3 | 70m pilot read 12-24; 160m open |",
    "| X4 | withdrawn 11-01 |",
])
def test_finished_text_in_the_queue_is_an_error(tmp_path, monkeypatch, row):
    out = _run(tmp_path, monkeypatch, lint_repo.rule_queue_open_only, f"## 1 · Next\n{row}\n")
    assert len(out) == 1


def test_the_header_and_open_wording_pass(tmp_path, monkeypatch):
    queue = ("A row leaves once done or closed.\n## 1 · Next\n"
             "| X1 | a closed-form check; F14 dropped from Phase 10, or run after it; not run |\n")
    assert _run(tmp_path, monkeypatch, lint_repo.rule_queue_open_only, queue) == []


QUEUE = "## 1 · Next\n| X19t-p | the toy | \n| X12 | column |\n"


def test_a_new_page_without_the_line_is_an_error(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, lint_repo.rule_page_queue_line, QUEUE,
               "## X30 on one page (read 2026-12-30)\ntext\n## next\n**Queue:** closes nothing\n")
    assert len(out) == 1 and "no `**Queue:**" in out[0]


def test_a_page_closing_a_live_row_is_an_error(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, lint_repo.rule_page_queue_line, QUEUE,
               "## X30 closed 2026-12-30 at its exit\n**Queue:** closes X9, X19t-p.\n")
    assert len(out) == 1 and "X19t-p" in out[0]


@pytest.mark.parametrize("ids", ["X19t", "X13 (d)", "X13 and X14", "W2; W3", "Blocked 9"])
def test_an_id_it_cannot_clear_is_refused(tmp_path, monkeypatch, ids):
    """A bare thread ID over its split rows, a queued old decision, and anything that is not an ID."""
    out = _run(tmp_path, monkeypatch, lint_repo.rule_page_queue_line, QUEUE + "- 9. P-S1.\n",
               f"### X30 on one page (read 2026-12-30)\n**Queue:** closes {ids}\n")
    assert len(out) == 1, out


def test_old_pages_and_honest_lines_pass(tmp_path, monkeypatch):
    status = ("## X10 on one page (closed 2026-12-20)\n"
              "## X30 on one page (read 2026-12-30)\n**Queue:** closes nothing\n"
              "## X31 on one page (read 2026-12-30)\n**Queue:** closes X9\n")
    assert _run(tmp_path, monkeypatch, lint_repo.rule_page_queue_line, QUEUE, status) == []


def test_the_tree_passes():
    lint = lint_repo.Linter()
    lint_repo.rule_queue_open_only(lint)
    lint_repo.rule_page_queue_line(lint)
    assert [f.render() for f in lint.findings] == []
