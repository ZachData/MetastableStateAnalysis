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
    out = _run(tmp_path, monkeypatch, {"trackX/design-X1.md": "# X1\n\n## U1 (frozen 2026-12-18)\n"})
    assert len(out) == 1 and "design-X1.md" in out[0] and "design-preflight" in out[0]


def test_a_cited_report_an_argued_omission_or_no_freeze_pass(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, {
        "trackX/design-A.md": "## U1 (frozen)\n`python -m tools.design_preflight` report sha256 `abc`\n",
        "trackX/design-B.md": "## U1 (Frozen)\n## No `tools.design_preflight` report\nwhy\n",
        "trackX/design-C.md": "## U1 (proposed)\n",
        "trackX/sub/design-D.md": "## frozen\n",
    }, grandfathered=["trackX/sub/design-D.md"])
    assert out == []


def test_a_design_frozen_since_12_29_says_what_was_tried(tmp_path, monkeypatch):
    """Three controls and nulls of 12-28 were frozen without a planted run (LESSONS.md 6)."""
    base = "design_preflight omitted\n"
    out = _run(tmp_path, monkeypatch, {
        "trackX/design-A.md": base + "**Frozen 2026-12-29, before any output.**\n",
        "trackX/design-B.md": base + "## U1 (frozen and pushed 2027-01-02)\nTried before the freeze: nothing, why\n",
        "trackX/design-C.md": base + "**Frozen 2026-12-28.**\n",
    })
    assert len(out) == 1 and "design-A.md" in out[0] and "Tried before the freeze" in out[0]


def test_archive_is_exempt_and_the_real_repo_is_clean(tmp_path, monkeypatch):
    assert _run(tmp_path, monkeypatch, {"archive/design-Z.md": "frozen\n"}) == []
    monkeypatch.undo()
    lint = lint_repo.Linter()
    lint_repo.rule_design_preflight(lint)
    assert lint.findings == []
