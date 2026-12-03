"""tools/lint_repo.py rule 11, json-writer: every direct JSON write outside the exempt dirs is a
finding unless its line is marked `# json-writer: <reason>` or its module is on the frozen,
counted allowlist. A rule that cannot fail is lesson 2 in LESSONS.md, so each branch is
exercised on a temp tree (/challenge-pr on #421, findings 1-4)."""
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import lint_repo  # noqa: E402


def _run(tmp_path, monkeypatch, files: dict, allow=(), cap=None, writes=None):
    monkeypatch.setattr(lint_repo, "ROOT", tmp_path)
    monkeypatch.setattr(lint_repo, "_tracked", lambda: None)
    if cap is not None:
        monkeypatch.setattr(lint_repo, "_JSON_ALLOWLIST_MAX", cap)
    if writes is not None:
        monkeypatch.setattr(lint_repo, "_JSON_ALLOWLIST_WRITES", writes)
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    (tmp_path / "tools").mkdir(exist_ok=True)
    (tmp_path / lint_repo.JSON_ALLOWLIST).write_text("# frozen\n" + "\n".join(allow) + "\n")
    lint = lint_repo.Linter()
    lint_repo.rule_json_writer(lint)
    def rel(f):
        q = Path(str(f.path))
        return (q.relative_to(tmp_path) if q.is_absolute() else q).as_posix()
    return [(rel(f), f.line) for f in lint.findings]


WRITES = "import json\n\ndef go(p, x):\n    json.dump(x, open(p, 'w'))\n"
AL = "tools/json_writers_allowlist.cfg"


def test_a_new_direct_writer_is_refused_at_its_write(tmp_path, monkeypatch):
    assert _run(tmp_path, monkeypatch, {"trackC_writeup/new.py": WRITES}) == [("trackC_writeup/new.py", 4)]


@pytest.mark.parametrize("src, line", [
    ("import json\nfrom pathlib import Path\nPath('r.json').write_text(json.dumps({}))\n", 3),
    ("import json\nwith open('l.jsonl', 'a') as log:\n    log.write(json.dumps({'s': 1}) + '\\n')\n", 3),  # finding 1
    ("import json\nfrom pathlib import Path\nPath('r.json').write_text(\n    json.dumps({}))\n", 3),    # finding 2
])
def test_each_write_form_is_found_at_the_line_its_call_starts(tmp_path, monkeypatch, src, line):
    assert _run(tmp_path, monkeypatch, {"a/b.py": src}) == [("a/b.py", line)]


def test_importing_core_records_is_not_an_escape(tmp_path, monkeypatch):
    """Finding 3: a comment naming core.records, or a real import beside a direct dump, passed before."""
    src = "# unlike core.records, quick\nfrom core.records import write_record\n" + WRITES
    assert _run(tmp_path, monkeypatch, {"a/b.py": src}) == [("a/b.py", 6)]


def test_a_marked_line_passes_and_an_empty_reason_does_not(tmp_path, monkeypatch):
    ok = "import json\njson.dump({}, open('m', 'w'))  # json-writer: marker file\n"
    empty = "import json\njson.dump({}, open('m', 'w'))  # json-writer:\n"
    assert _run(tmp_path, monkeypatch, {"a/ok.py": ok, "a/empty.py": empty}) == [("a/empty.py", 2)]


@pytest.mark.parametrize("files, allow", [
    ({"trackC_writeup/old.py": WRITES}, ("trackC_writeup/old.py 1",)),             # frozen at its count
    ({"tests/test_x.py": WRITES, "tools/t.py": WRITES, "scripts/s.py": WRITES}, ()),  # exempt
    ({"a/printer.py": "import json\nprint(json.dumps({'a': 1}))\n"}, ()),            # not a write
])
def test_passes(tmp_path, monkeypatch, files, allow):
    assert _run(tmp_path, monkeypatch, files, allow) == []


def test_an_allowlisted_module_cannot_gain_a_write(tmp_path, monkeypatch):
    two = WRITES + "    json.dump(x, open(p + '2', 'w'))\n"
    assert _run(tmp_path, monkeypatch, {"a/old.py": two}, ("a/old.py 1",)) == [("a/old.py", 5)]


TWO = WRITES + "    json.dump(x, open(p + '2', 'w'))\n"


@pytest.mark.parametrize("files, allow, cap, writes", [
    ({}, ("a/gone.py 1",), None, None),                            # stale: the module no longer writes
    ({"a/old.py": WRITES}, ("a/old.py 2",), None, None),           # count above the module's writes
    ({"a/old.py": WRITES}, ("a/old.py 1", "a/x.py 0"), 9, None),   # a zero entry is stale too
    ({"a/old.py": WRITES}, ("a/old.py 1", "a/y.py 1"), 1, 9),      # more entries than the frozen max
    ({"a/old.py": TWO}, ("a/old.py 2",), 9, 1),                    # a raised count (#422 finding 1)
])
def test_the_allowlist_only_shrinks(tmp_path, monkeypatch, files, allow, cap, writes):
    found = _run(tmp_path, monkeypatch, files, allow, cap, writes)
    assert found and all(rel == AL for rel, _ in found)


def test_a_malformed_entry_is_a_finding_not_a_crash(tmp_path, monkeypatch):
    found = _run(tmp_path, monkeypatch, {"a/old.py": WRITES}, ("a/old.py one",))
    assert (AL, 2) in found and ("a/old.py", 4) in found        # the entry is not honoured


def test_the_real_tree_passes():
    lint = lint_repo.Linter()
    lint_repo.rule_json_writer(lint)
    assert lint.findings == []


def test_the_real_allowlist_is_at_its_frozen_max():
    """Lowering both constants when an entry goes or a count drops is part of that change."""
    allow = lint_repo.read_json_allowlist()
    assert len(allow) == lint_repo._JSON_ALLOWLIST_MAX
    assert sum(allow.values()) == lint_repo._JSON_ALLOWLIST_WRITES
