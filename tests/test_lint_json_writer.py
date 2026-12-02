"""tools/lint_repo.py rule 11, json-writer: a new module that writes JSON must use core.records.
A rule that cannot fail is lesson 2 in LESSONS.md, so each branch is exercised on a temp tree."""
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import lint_repo  # noqa: E402


def _run(tmp_path, monkeypatch, files: dict, allow=()):
    monkeypatch.setattr(lint_repo, "ROOT", tmp_path)
    monkeypatch.setattr(lint_repo, "_tracked", lambda: None)
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    (tmp_path / "tools").mkdir(exist_ok=True)
    (tmp_path / lint_repo.JSON_ALLOWLIST).write_text("# frozen\n" + "\n".join(allow) + "\n")
    lint = lint_repo.Linter()
    lint_repo.rule_json_writer(lint)
    return [(Path(str(f.path)).as_posix(), f.line) for f in lint.findings]


WRITES = "import json\n\ndef go(p, x):\n    json.dump(x, open(p, 'w'))\n"


def test_a_new_direct_writer_is_refused_at_its_write(tmp_path, monkeypatch):
    assert _run(tmp_path, monkeypatch, {"trackC_writeup/new.py": WRITES}) == [("trackC_writeup/new.py", 4)]


def test_write_text_of_json_dumps_counts_too(tmp_path, monkeypatch):
    src = "import json\nfrom pathlib import Path\nPath('r.json').write_text(json.dumps({}))\n"
    assert _run(tmp_path, monkeypatch, {"a/b.py": src}) == [("a/b.py", 3)]


@pytest.mark.parametrize("files, allow", [
    ({"trackC_writeup/old.py": WRITES}, ("trackC_writeup/old.py",)),               # frozen
    ({"trackC_writeup/new.py": "from core.records import write_record\n" + WRITES}, ()),
    ({"tests/test_x.py": WRITES, "tools/t.py": WRITES, "scripts/s.py": WRITES}, ()),  # exempt
    ({"a/printer.py": "import json\nprint(json.dumps({'a': 1}))\n"}, ()),            # not a write
])
def test_passes(tmp_path, monkeypatch, files, allow):
    assert _run(tmp_path, monkeypatch, files, allow) == []


def test_the_real_tree_passes():
    lint = lint_repo.Linter()
    lint_repo.rule_json_writer(lint)
    assert lint.findings == []
