"""The C8 §7 paragraph in `trackC_writeup/draft-C8-paper.md`, pasted into a copy of `paper/` with its
drafted `paper_slots.json` entries, leaves no number `paper_check` cannot account for; without the
entries it does (`/challenge-pr` on #431, finding 3: the check is repeated, not run once)."""
import json
import re
import shutil

import pytest

from trackC_writeup import numbers as n
from trackC_writeup import paper_check as pc

pytestmark = pytest.mark.pure  # as test_trackC_paper.py: paper_check and the tracked numbers.json only

DRAFT = n.HERE / "draft-C8-paper.md"


def _blocks():
    text = DRAFT.read_text()
    latex = re.search(r"```latex\n(.*?)```", text, re.S).group(1).replace(r"\citep{?library}", "")
    slots = json.loads(re.search(r"```json\n(.*?)```", text, re.S).group(1))
    return latex, slots


def _unsourced(tmp_path, monkeypatch, extra_slots):
    latex, _ = _blocks()
    paper = tmp_path / "paper"
    shutil.copytree(pc.PAPER, paper)
    tex = (paper / "main.tex").read_text()
    i = tex.index(r"\end{document}")
    (paper / "main.tex").write_text(tex[:i] + latex + "\n" + tex[i:])
    slots = tmp_path / "slots.json"
    slots.write_text(json.dumps(json.loads(pc.SLOTS.read_text()) + extra_slots))
    monkeypatch.setattr(pc, "PAPER", paper)
    monkeypatch.setattr(pc, "SLOTS", slots)
    return [num for _, _, num, _ in pc.unsourced(json.loads(n.TABLE.read_text())["keys"])]


def test_drafted_slots_account_for_the_paragraph(tmp_path, monkeypatch):
    _, slots = _blocks()
    assert _unsourced(tmp_path, monkeypatch, slots) == []


def test_without_the_slots_the_paragraph_is_flagged(tmp_path, monkeypatch):
    assert len(_unsourced(tmp_path, monkeypatch, [])) >= 4
