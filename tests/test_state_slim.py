"""tools/state_slim.py: which Blocked items move, and that verify catches lost text (synthetic)."""
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import state_slim  # noqa: E402

STATE = [
    "# STATE", "", "## Blocked on the user",
    "2. **An open item.** yours.",
    "7. *(Decided (a), 2026-10-01: done.)* Options were (a), (b). · 8. *(Decided (b): taken.)* "
    "**Still yours:** a sub-question. · 112, 113. *(Both decided (a).)* Long option text.",
    "", "## Open PRs and branches", "none",
]


def test_moves_only_fully_decided_items_and_keeps_multi_number_ids_whole():
    new, moved, kept = state_slim.split_blocked(STATE)
    assert [m.split(".")[0] for m in moved] == ["7", "112, 113"]
    assert kept == ["8"]
    body = "\n".join(new)
    assert "2. **An open item.**" in body and "8. *(Decided (b)" in body
    assert "112, " not in body          # #413: the first script left "112, " dangling


def test_verify_catches_a_dropped_span():
    new, moved, _ = state_slim.split_blocked(STATE)
    log = "\n\n".join(moved)
    assert state_slim.verify(STATE, new, log, old_log="") == []
    assert state_slim.verify(STATE, new, "\n\n".join(moved[:1]), old_log="") != []


def test_verify_does_not_excuse_text_that_was_already_in_the_log():
    """CodeRabbit on #416: a dropped line whose text sits in older history must still be lost."""
    old, new = ["a", "kept line", "dropped line"], ["a", "kept line"]
    history = "older\n\ndropped line"
    assert state_slim.verify(old, new, history, old_log=history) != []   # old history excuses nothing
    assert state_slim.verify(old, new, history + "\n\nkept", old_log=history) != []


def test_a_numbered_bold_inside_an_item_is_not_a_new_item():
    """#420 review: "(c) tier 1. **D4, order:** ..." inside Blocked 169 was split off and orphaned."""
    lines = ["## Blocked on the user",
             "169. *(Decided (d).)* Options: (c) tier 1. **D4, order:** (a) or (b). · 170. **Open.**",
             "", "## Open PRs and branches"]
    new, moved, _ = state_slim.split_blocked(lines)
    assert moved == ["169. *(Decided (d).)* Options: (c) tier 1. **D4, order:** (a) or (b)."]
    assert "D4" not in "\n".join(new) and "170. **Open.**" in "\n".join(new)


def test_items_chained_after_a_closed_stub_are_split_and_open_ones_stay():
    """2026-12-03: this line shape moved the open items 208 and 210 out of STATE whole."""
    lines = ["## Blocked on the user",
             "205. *(Decided (a); text: `log`.)* 206. *(Decided (a); text: `log`.)* "
             "208. **P-AB1 counts twice (yours).** Options (a), (b). 210. **What next?** (a) or (b).",
             "", "## Open PRs and branches"]
    new, moved, _ = state_slim.split_blocked(lines)
    assert [m.split(".")[0] for m in moved] == ["205", "206"]
    body = "\n".join(new)
    assert "208. **P-AB1" in body and "210. **What next?**" in body


def test_a_decided_item_carrying_an_open_one_is_refused():
    lines = ["## Blocked on the user",
             "209. *(Decided (b).)* Context. 210. **What next?** (a) or (b).",
             "", "## Open PRs and branches"]
    with pytest.raises(SystemExit, match="REFUSE: item 209"):
        state_slim.split_blocked(lines)
