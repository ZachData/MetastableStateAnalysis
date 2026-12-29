"""tools/lint_repo.py rule 12, require-text-key: a write_record call whose `require=` key the same function
sets, on the record it writes, to text is refused before the run, not after it (LESSONS.md 2, 2026-12-17).
Each branch on constructed source; the two X19′ readers as they were first pushed are the known positives."""
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import lint_repo  # noqa: E402

F = lint_repo.require_text_keys


def test_fstring_and_constant_are_found():
    src = '''
def read(a):
    res = {"code": 1, "cells": {"x": 1.0}}
    res["reading"] = f"{a}, b"
    write_record(p, res, require=(("reading",),))
def read2(a):
    write_record(p, {"label": "x", "n": 3}, require=("label",))
'''
    assert F(src) == [(5, "reading"), (7, "label")]


def test_a_text_field_read_from_another_record_is_found():
    src = '''
def read(a):
    res = {}
    res["reading"] = res["pythia-410m"]["reading"]
    write_record(p, res, require=(("reading",),))
'''
    assert F(src) == [(5, "reading")]


def test_a_call_annotated_str_is_found_and_others_are_not():
    src = '''
def label(x) -> str:
    return "a"
def verdict(x) -> bool:
    return True
def read(a):
    res = {"pass": verdict(a), "lab": label(a), "rows": rows(a)}
    write_record(p, res, require=["pass", "rows"])
    write_record(q, res, require=["lab"])
'''
    assert F(src) == [(9, "lab")]


def test_numeric_keys_other_records_and_the_escape_pass():
    src = '''
def read(a):
    want = {"pc1": "PC 1 singled out"}
    res = {"pc1": {"label": "x", "T": [1, 2]}}
    res["cells"] = {"n": 3}
    write_record(p, res, require=(("pc1",), ("cells",)))
    res["reading"] = "x"
    write_record(p, res, require=(("reading",),))  # require: a test of the escape
'''
    assert F(src) == []


def test_the_x19p_readers_as_first_pushed():
    for text in (
        'def read(a):\n    res = {"code": c}\n    res["reading"] = f"{c}, {q}"\n'
        '    write_record(out / "reading.json", res, require=(("reading",),))\n',
        'def read(a):\n    res = {"code": c}\n    res["reading"] = res["pythia-410m"]["reading"]\n'
        '    write_record(out / "reading.json", res, require=(("reading",),))\n',
    ):
        assert [k for _, k in F(text)] == ["reading"]


def test_the_repo_is_clean():
    lint = lint_repo.Linter()
    lint_repo.rule_require_text_keys(lint)
    assert [f.render() for f in lint.findings] == []


def test_round_2_cases():
    """CodeRabbit on #486, round 2: a tuple component keeps its dots; a nested function's record is its own; a
    record rebound before the call drops the old values; a text value after the call does not reach it."""
    src = '''
def a(p):
    write_record(p, {"score": "label", "score.v1": 1}, require=(("score.v1",),))
    write_record(p, {"score": "label"}, require=("score.v1",))
def b(p):
    def helper():
        res = {"reading": "label"}
        write_record(p, res, require=(("reading",),))
    res = {"reading": 1}
    write_record(p, res, require=(("reading",),))
def c(p):
    res = {"reading": "label"}
    res = {"reading": 1}
    write_record(p, res, require=(("reading",),))
    res["reading"] = "later"
'''
    assert F(src) == [(4, "score"), (8, "reading")]


def test_a_dict_of_words_filled_after_it_is_made():
    """x13w, 12-27: ``res = {"labels": {}}`` then ``res["labels"][k] = label(...)`` under ``require=["labels"]``."""
    src = '''
def label(a) -> str:
    return "stays"

def read(out):
    res = {"labels": {}, "shares": {}}
    for k in (1, 2):
        res["labels"][str(k)] = label(k)
        res["shares"][str(k)] = 0.5 * k
    write_record(out, res, require=["labels", "shares"])
'''
    assert [key for _, key in F(src)] == ["labels"]


def test_a_dict_that_gets_numbers_another_way_is_not_flagged():
    for after in ('res["cells"].update({"n": 1})', 'res["cells"] = {"n": 1}'):
        src = f'''
def read(out):
    res = {{"cells": {{}}}}
    res["cells"]["label"] = "ok"
    {after}
    write_record(out, res, require=["cells"])
'''
        assert F(src) == [], after


def test_a_comprehension_over_words_is_found():
    """X22 B1's reader (2026-12-28): the required keys held `{str(s): w[s] for s in w}` with `w[s]` a `-> str` call
    or a literal; `write_record` refused after three seeds' run."""
    src = '''
def word(v) -> str:
    return "a"
def read(a):
    w4, w5 = {}, {}
    for s in a:
        w4[s] = word(s) if s else "refused"
        w5[s] = len(a)
    out = {"words": {str(s): w4[s] for s in w4}, "counts": {str(s): w5[s] for s in w5},
           "also": {str(s): "x" for s in w4}}
    write_record(p, out, require=("words", "counts", "also"))
'''
    assert [k for _, k in F(src)] == ["words", "also"]


def test_a_comprehension_keeps_a_literal_dicts_own_values():
    """CodeRabbit on #496: a number already in the literal keeps the filled dict from reading as all words."""
    src = '''
def read(a):
    w = {"n": 1}
    w["label"] = "ok"
    write_record(p, {"cells": {k: w[k] for k in w}}, require=("cells",))
'''
    assert F(src) == []


def test_a_conditional_rebinding_keeps_both_possibilities():
    """CodeRabbit on #496: the number bound first is still there when the branch does not run."""
    src = '''
def read(a):
    w = {"n": 1}
    if a:
        w = {"label": "ok"}
    write_record(p, {"cells": {k: w[k] for k in w}}, require=("cells",))
'''
    assert F(src) == []


def test_a_mapping_that_arrives_or_is_a_loop_target_is_unknown():
    """CodeRabbit on #496: a parameter and a loop's ``w`` may already hold numbers."""
    for src in ('''
def read(w):
    w["label"] = "ok"
    write_record(p, {"cells": {k: w[k] for k in w}}, require=("cells",))
''', '''
def read(rows):
    w = {}
    for w in rows:
        w["label"] = "ok"
    write_record(p, {"cells": {k: w[k] for k in w}}, require=("cells",))
'''):
        assert F(src) == []


def test_a_mapping_handed_to_a_helper_is_unknown():
    """CodeRabbit on #496: the helper may add numbers."""
    src = '''
def read(p):
    w = {"label": "ok"}
    %s
    write_record(p, {"cells": {k: w[k] for k in w}}, require=("cells",))
'''
    assert F(src % "fill(w)") == [] and F(src % "self.fill(into=w)") == []
    assert [k for _, k in F(src % "print(len(w))")] == ["cells"]


def test_other_ways_of_adding_to_the_source_dict():
    """An augmented assignment, ``setdefault`` and an annotated rebinding (CodeRabbit on #496)."""
    for line in ('w |= {"n": 1}', 'w.setdefault("n", 1)', 'w: dict = {"n": 1}'):
        src = f'''
def read(a):
    w = {{}}
    w["label"] = "ok"
    {line}
    write_record(p, {{"cells": {{k: w[k] for k in w}}}}, require=("cells",))
'''
        assert F(src) == [], line


def test_a_comprehension_is_not_flagged_when_the_source_is_unknown():
    """PR #496's review: a shadowed name, a later assignment and ``update`` each leave the key possibly numeric."""
    shadow = '''
def read(a):
    w = {}
    w["label"] = "ok"
    write_record(p, {"cells": {k: w[k] for w in ({"n": 1},) for k in w}}, require=("cells",))
'''
    later = '''
def read(a):
    w = {"n": 1}
    out = {"cells": {k: w[k] for k in w}}
    w["label"] = "later"
    write_record(p, out, require=("cells",))
'''
    updated = '''
def read(a):
    w = {}
    w["label"] = "ok"
    w.update({"n": 1})
    write_record(p, {"cells": {k: w[k] for k in w}}, require=("cells",))
'''
    assert F(shadow) == [] and F(updated) == []
    assert F(later) == []
