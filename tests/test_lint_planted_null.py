"""tools/lint_repo.py rule 16, planted-null-fault: a `design-*.md` with a planted null says what it would fail on,
unless grandfathered (LESSONS.md 6, 2026-12-24: a null drawn from the bar's own generator, a third time). On a temp
tree."""
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import lint_repo  # noqa: E402


def _run(tmp_path, monkeypatch, files: dict, grandfathered=()):
    monkeypatch.setattr(lint_repo, "ROOT", tmp_path)
    monkeypatch.setattr(lint_repo, "_PLANTED_NULL_GRANDFATHERED", frozenset(grandfathered))
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    lint = lint_repo.Linter()
    lint_repo.rule_planted_null_fault(lint)
    return sorted(f.render() for f in lint.findings)


def test_a_planted_null_with_no_named_fault_is_an_error(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, {"trackX/design-X1.md": "Gate: a planted\nnull, five held-out draws.\n"})
    assert len(out) == 1 and "design-X1.md" in out[0] and "planted-null-fault" in out[0]


def test_a_named_fault_no_planted_null_or_grandfathered_pass(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, {
        "trackX/design-A.md": "5. **Gate, planted null:** five draws. **Planted null\nfails if** the bar is handicapped.\n",
        "trackX/design-B.md": "No gate here.\n",
        "trackX/design-C.md": "planted null\n",
        "archive/design-D.md": "planted null\n",
    }, grandfathered=["trackX/design-C.md"])
    assert out == []


def test_the_real_repo_is_clean():
    lint = lint_repo.Linter()
    lint_repo.rule_planted_null_fault(lint)
    assert lint.findings == []
