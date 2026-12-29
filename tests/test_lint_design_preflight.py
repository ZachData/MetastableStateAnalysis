"""tools/lint_repo.py rule 13, design-preflight: a `design-*.md` that says "frozen" must mention
`design_preflight` (a cited report or an argued omission) unless it is on the grandfathered list, which only
shrinks (LESSONS.md 6, 2026-12-17: seven designs in a row froze with neither). Each branch on a temp tree."""
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import lint_repo  # noqa: E402


def _run(tmp_path, monkeypatch, files: dict, grandfathered=()):
    monkeypatch.setattr(lint_repo, "ROOT", tmp_path)
    monkeypatch.setattr(lint_repo, "_PREFLIGHT_GRANDFATHERED", frozenset(grandfathered))
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    lint = lint_repo.Linter()
    lint_repo.rule_design_preflight(lint)
    return sorted(f.render() for f in lint.findings)


def test_a_frozen_design_without_a_preflight_is_an_error(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, {"trackX/design-X1.md": "# X1\n\n## U1 (frozen 2026-12-18)\nTried before the freeze: x\n"})
    assert len(out) == 1 and "design-X1.md" in out[0] and "design-preflight" in out[0]


def test_a_cited_report_an_argued_omission_or_no_freeze_pass(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, {
        "trackX/design-A.md": "## U1 (frozen)\n`python -m tools.design_preflight` report sha256 `abc`\nTried before the freeze: x\n",
        "trackX/design-B.md": "## U1 (Frozen)\n## No `tools.design_preflight` report\nwhy\nTried before the freeze: x\n",
        "trackX/design-C.md": "## U1 (proposed)\n",
        "trackX/sub/design-D.md": "## frozen\n",
        "tools/freeze_baseline.cfg": "trackX/sub/design-D.md 1\n",
    }, grandfathered=["trackX/sub/design-D.md"])
    assert out == []


@pytest.mark.parametrize("text", [
    "**Frozen 2027-01-05, before any output.**",
    "**Written 2027-01-05, frozen before any output.**",
    "70m pilot frozen 01-05",
    "## U2 (2027-01-05), frozen before output",
    "Written before the run and\nfrozen\non 2027-01-05.",
])
def test_a_new_frozen_design_says_what_was_tried(tmp_path, monkeypatch, text):
    """No date is read (`/challenge-pr` on #496, fourth round: five of these passed a date pattern)."""
    bare = "design_preflight omitted\n" + text + "\n"
    assert len(_run(tmp_path, monkeypatch, {"trackX/design-A.md": bare})) == 1
    monkeypatch.undo()
    assert _run(tmp_path, monkeypatch, {"trackX/design-A.md": bare + "Tried before the freeze: nothing, why\n"}) == []


def test_every_amendment_needs_its_own_line_also_in_an_old_design(tmp_path, monkeypatch):
    """The permutation null, one of the three instances, was an amendment inside an existing file."""
    new = "design_preflight\n## Frozen\nTried before the freeze: a\n**Amendment 1** (before any output)\n"
    old = "design_preflight\n## Frozen\n## Amendment 1\n"
    cfg = "# baseline\ntrackX/design-O.md 2\n"
    out = _run(tmp_path, monkeypatch, {"trackX/design-N.md": new, "trackX/design-O.md": old,
                                       "tools/freeze_baseline.cfg": cfg})
    assert len(out) == 1 and "design-N.md" in out[0]
    monkeypatch.undo()
    out = _run(tmp_path, monkeypatch, {"trackX/design-O.md": old + "**Amendment 2**\n",
                                       "trackX/design-N.md": new + "Tried before the freeze: b\n"})
    assert len(out) == 1 and "design-O.md" in out[0]


@pytest.mark.parametrize("line", [
    "## Amendment 1", "## Amendments", "## Amended at the freeze (2027-01-05)", "**Amended a second time**",
    "*Amended 2027-01-05 after the first cell refused*", "_Amended 2027-01-05_", "__Amended__",
    "- **Amendment 1**: a new null", "2. **Amended**, before code",
])
def test_the_ways_an_amendment_is_written(tmp_path, monkeypatch, line):
    """`/challenge-pr` on #496, fifth round: "Amended", the other usual form, passed."""
    out = _run(tmp_path, monkeypatch, {"trackX/design-O.md": "design_preflight\n## Frozen\n" + line + "\n",
                                       "tools/freeze_baseline.cfg": "trackX/design-O.md 1\n"})
    assert len(out) == 1 and "Tried before the freeze" in out[0]


def test_the_preflight_grandfather_list_does_not_exempt_a_new_amendment(tmp_path, monkeypatch):
    """CodeRabbit on #496: the two checks are independent."""
    out = _run(tmp_path, monkeypatch, {"trackX/design-G.md": "## Frozen\n## Amendment 1\n",
                                       "tools/freeze_baseline.cfg": "trackX/design-G.md 1\n"},
               grandfathered=["trackX/design-G.md"])
    assert len(out) == 1 and "Tried before the freeze" in out[0]


def test_archive_is_exempt_and_the_real_repo_is_clean(tmp_path, monkeypatch):
    assert _run(tmp_path, monkeypatch, {"archive/design-Z.md": "frozen\n"}) == []
    monkeypatch.undo()
    lint = lint_repo.Linter()
    lint_repo.rule_design_preflight(lint)
    assert lint.findings == []
