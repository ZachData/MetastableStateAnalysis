"""Rule 20: a memo or queue line about a decided item cites the decision's date (tools/lint_repo.py)."""
import pytest

from tools import lint_repo as lr

pytestmark = pytest.mark.pure

LOG = """## Decisions taken 2026-12-10 05:15
| item | decision |
| 7 (P-ST1) | **(a)**: dropped |
| 210 / 212 | leave dropped |
| 116″ | redraw |
## Another heading
| 9 | not a decision table |
"""


def test_rows_are_read_from_decision_tables_only():
    assert lr.decided_items(LOG) == {7: {"12-10"}, 210: {"12-10"}, 212: {"12-10"}}


def test_a_memo_section_and_a_queue_line_are_found():
    memo = "## 11, 19 · Phase 1d\nbody\n## 7 · The rung\nyou dropped it on 12-10\n"
    got = lr.asked_items("docs/decisions_2026-12-29.md", memo)
    assert [(n, "12-10" in body) for _, n, body in got] == [([11, 19], False), ([7], True)]
    queue = "## 4 · x\n- 7. not here\n## 5 · Waiting\n- 7. Which rung.\n## 6 · y\n- 7. nor here\n"
    assert [n for _, n, _ in lr.asked_items("docs/EXTENDED_STATE.md", queue)] == [[7]]
