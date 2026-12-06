"""core/records.py: the writer refuses missing, empty, non-finite and constant required values
(LESSONS.md 2), including the holes `/challenge-pr` on #416 showed."""
import json
import math

import pytest

from core.records import RecordRefused, populated, write_record

pytestmark = pytest.mark.pure

GOOD = {"S": {"a": [0, 1, 3], "b": [[2, 0], [1, 1]]}, "R": {"t1": 1.9, "t2": 2.1}, "label": "x"}


def test_a_populated_record_is_written_with_its_counts(tmp_path):
    p = write_record(tmp_path / "sub" / "r.json", GOOD, require=("S", "R"))
    body = json.loads(p.read_text())
    assert body["S"] == GOOD["S"]
    assert body["_populated"]["S"] == {"n": 7, "n_missing": 0, "n_finite": 7, "n_unique": 4}
    assert [x.name for x in (tmp_path / "sub").iterdir()] == ["r.json"]   # no temp file left


@pytest.mark.parametrize("bad, why", [
    ({"S": []}, "empty"),
    ({"S": {"a": [], "b": {}}}, "empty"),
    ({"S": ["n/a"]}, "empty"),
    ({"S": [None] * 98 + [1, 2]}, "98 of 100 values are missing"),     # #416 finding 1
    ({"S": [1.0, math.nan]}, "NaN or inf"),
    ({"S": [1.0, math.inf]}, "NaN or inf"),
    ({"S": [0, 0, 0, 0]}, "constant"),
    ({"T": [1, 2]}, "missing"),
])
def test_refusals_write_nothing(tmp_path, bad, why):
    with pytest.raises(RecordRefused, match=why):
        write_record(tmp_path / "r.json", bad, require=("S",))
    assert not (tmp_path / "r.json").exists()


def test_require_each_catches_one_dead_child_a_pooled_parent_hides():
    """#416 finding 2: pooled, {"0.0001": [0, 0], "0.0003": [1, 2]} passes; per child it does not."""
    rec = {"pairs": {"M": {"per_tau": {"9.61e-05": [1, 2], "0.0001": [0, 0], "0.0003": [1, 2]}}}}
    assert populated(rec, ("pairs.M.per_tau",))
    with pytest.raises(RecordRefused, match="pairs/M/per_tau/0.0001"):
        populated(rec, require_each=(("pairs", "M", "per_tau"),))


def test_tuple_paths_reach_keys_with_dots():
    rec = {"S": {"BKup": {"0.0001": [1, 2, 3]}}}
    assert populated(rec, (("S", "BKup", "0.0001"),))["S/BKup/0.0001"]["n"] == 3
    with pytest.raises(RecordRefused, match="missing"):
        populated(rec, ("S.BKup.0.0001",))          # dotted string splits the τ key


def test_min_n():
    with pytest.raises(RecordRefused, match="fewer than min_n = 256"):
        populated({"S": list(range(10))}, ("S",), min_n=256)


def test_constant_allowed_only_with_a_reason_written_into_the_record(tmp_path):
    p = write_record(tmp_path / "r.json", {"S": [0, 0]}, require=("S",),
                     allow_constant={"S": "zero on every item by design"})
    assert json.loads(p.read_text())["_populated"]["S"]["constant_allowed"] == "zero on every item by design"
    assert populated({"S": 0}, ("S",))["S"]["n"] == 1            # one value is not "constant"


def test_nan_outside_required_paths_is_refused_by_name(tmp_path):
    with pytest.raises(RecordRefused, match="'beside/x\\[1\\]'"):
        write_record(tmp_path / "r.json", {**GOOD, "beside": {"x": [1.0, math.nan]}}, require=("S",))
    assert not (tmp_path / "r.json").exists()


def test_numpy_values_are_checked_and_written(tmp_path):
    np = pytest.importorskip("numpy")
    rec = {"S": np.array([1, 2, 3], dtype=np.int64), "m": np.float32(0.5), "k": np.int64(7)}
    body = json.loads(write_record(tmp_path / "r.json", rec, require=("S", "m")).read_text())
    assert body["S"] == [1, 2, 3] and body["m"] == 0.5 and body["k"] == 7


def test_a_record_that_checks_nothing_is_refused(tmp_path):
    with pytest.raises(RecordRefused, match="nothing required"):
        write_record(tmp_path / "r.json", GOOD)
    with pytest.raises(RecordRefused, match="reserved"):
        write_record(tmp_path / "r.json", {**GOOD, "_populated": {}}, require=("S",))


def test_large_integers_stay_distinct():
    """CodeRabbit on #416: float() merges 2**53 and 2**53 + 1, which read as constant."""
    assert populated({"S": [2**53, 2**53 + 1]}, ("S",))["S"]["n_unique"] == 2


def test_records_are_world_readable(tmp_path):
    p = write_record(tmp_path / "r.json", GOOD, require=("S",))
    assert p.stat().st_mode & 0o777 == 0o644


# ---------------------------------------------------------------------------
# Mutation gaps (2026-12-03, Blocked 205 (a)): each test states the guarantee it checks, not
# only the value the code happens to return (LESSONS.md 11, 2026-12-03).
# ---------------------------------------------------------------------------

def test_bools_count_as_numbers():
    """The docstring: 'bools count'. [True, False] is two numbers, two values."""
    assert populated({"S": [True, False]}, ("S",))["S"] == {"n": 2, "n_missing": 0, "n_finite": 2,
                                                          "n_unique": 2}


def test_refusal_messages_name_the_path_and_the_count():
    with pytest.raises(RecordRefused, match=r"^'S': 1 of 3 values are NaN or inf$"):
        populated({"S": [1.0, 2.0, math.nan]}, ("S",))
    with pytest.raises(RecordRefused, match=r"^'S': 0 numbers, fewer than min_n = 1 \(empty\)$"):
        populated({"S": []}, ("S",))
    with pytest.raises(RecordRefused, match=r"^'S': 2 numbers, fewer than min_n = 3$"):
        populated({"S": [1, 2]}, ("S",), min_n=3)
    with pytest.raises(RecordRefused, match=r"^'S': all 2 values equal 0 \(constant\); name it in "
                                            r"allow_constant, with a reason, if that is the answer$"):
        populated({"S": [0, 0]}, ("S",))
    with pytest.raises(RecordRefused, match=r"^nothing required; a record that checks nothing is "
                                            r"the silent case this exists to stop$"):
        populated({"S": [1]})


def test_a_dotted_string_path_is_named_as_written_so_allow_constant_finds_it():
    """STATE's usage line: allow_constant={"S.BKL": ...} with require=("S.BKL",)."""
    out = populated({"S": {"BKL": [0, 0]}}, ("S.BKL",), allow_constant={"S.BKL": "0 by design"})
    assert out["S.BKL"]["constant_allowed"] == "0 by design"


def test_require_each_needs_a_non_empty_mapping():
    for node in ([1, 2], {}):
        with pytest.raises(RecordRefused, match=r"^'S': require_each needs a non-empty mapping$"):
            populated({"S": node, "R": [1, 2]}, ("R",), require_each=("S",))


def test_require_each_honours_allow_constant_by_parent_or_by_child():
    rec = {"P": {"a": [0, 0], "b": [1, 2]}}
    by_parent = populated(rec, require_each=("P",), allow_constant={"P": "all children may be 0"})
    assert by_parent["P/a"]["n"] == 2
    by_child = populated(rec, require_each=("P",), allow_constant={"P/a": "a is 0 by design"})
    assert by_child["P/a"]["constant_allowed"] == "a is 0 by design"


def test_write_record_passes_every_check_through(tmp_path):
    """write_record must refuse what populated refuses: require_each, min_n, allow_constant."""
    rec = {"P": {"a": [0, 0], "b": [1, 2]}}
    with pytest.raises(RecordRefused, match="P/a"):
        write_record(tmp_path / "r.json", rec, require_each=("P",))
    with pytest.raises(RecordRefused, match="fewer than min_n = 5"):
        write_record(tmp_path / "r.json", {"S": [1, 2, 3]}, require=("S",), min_n=5)
    assert not (tmp_path / "r.json").exists()
    p = write_record(tmp_path / "r.json", rec, require_each=("P",), allow_constant={"P/a": "by design"})
    assert json.loads(p.read_text())["_populated"]["P/a"]["constant_allowed"] == "by design"


def test_refusal_messages_of_the_writer(tmp_path):
    with pytest.raises(RecordRefused, match=r"^'_populated' is reserved for the writer's own counts$"):
        write_record(tmp_path / "r.json", {**GOOD, "_populated": {}}, require=("S",))
    with pytest.raises(RecordRefused, match=r"^'x': NaN or inf outside the required paths; JSON "
                                            r"cannot hold it, and writing None instead would hide it: "
                                            r"fix the value or require it$"):
        write_record(tmp_path / "r.json", {**GOOD, "x": math.inf}, require=("S",))


def test_a_nan_key_is_not_written(tmp_path):
    """allow_nan=False is the last guard: a NaN dict key is outside _nonfinite_path's walk."""
    with pytest.raises(ValueError, match="not JSON compliant"):
        write_record(tmp_path / "r.json", {**GOOD, "k": {math.nan: 1}}, require=("S",))
    assert list(tmp_path.iterdir()) == []                           # nor its temp file


def test_the_temp_file_is_beside_the_record_and_never_ends_in_json(tmp_path, monkeypatch):
    """The rename is atomic only within one filesystem, so the temp file sits in the record's own
    directory; it is named <record>.<random>.tmp, so a reader globbing *.json never sees it."""
    import tempfile
    seen = []
    real = tempfile.mkstemp

    def spy(*a, **k):
        fd, name = real(*a, **k)
        seen.append(name)
        return fd, name
    monkeypatch.setattr(tempfile, "mkstemp", spy)
    p = write_record(tmp_path / "deep" / "er" / "r.json", GOOD, require=("S",))   # parents made
    (name,) = seen
    from pathlib import Path
    assert Path(name).parent == p.parent and Path(name).name.startswith("r.json.")
    assert name.endswith(".tmp") and not Path(name).exists()


def test_indent_is_honoured_and_defaults_to_one(tmp_path):
    one = write_record(tmp_path / "a.json", {"S": [1, 2]}, require=("S",)).read_text()
    three = write_record(tmp_path / "b.json", {"S": [1, 2]}, require=("S",), indent=3).read_text()
    assert one.startswith('{\n "S": [\n  1,') and three.startswith('{\n   "S": [\n      1,')


def test_objects_with_tolist_are_written_through_plain(tmp_path):
    """Stdlib stand-in for numpy (the numpy test above skips without it)."""
    class Arr:
        def tolist(self):
            return [1, 2]
    body = json.loads(write_record(tmp_path / "r.json", {"S": Arr()}, require=("S",)).read_text())
    assert body["S"] == [1, 2]


def test_a_nan_under_an_empty_key_is_named_for_its_key_not_the_root(tmp_path):
    """#436 finding 2: {"": nan} was reported as '<root>'."""
    with pytest.raises(RecordRefused, match=r"^'': NaN or inf outside"):
        write_record(tmp_path / "r.json", {**GOOD, "": math.nan}, require=("S",))
    with pytest.raises(RecordRefused, match=r"^'/x': NaN or inf outside"):
        write_record(tmp_path / "r.json", {**GOOD, "": {"x": math.inf}}, require=("S",))
    from core.records import _nonfinite_path
    assert _nonfinite_path(math.nan) == "<root>" and _nonfinite_path([1.0, math.nan]) == "[1]"
    assert not (tmp_path / "r.json").exists()


def test_huge_integers_are_finite_numbers_not_an_overflow():
    """#436 finding 6: math.isfinite(10**400) raises OverflowError; an int is always finite."""
    assert populated({"S": [10**400, 1]}, ("S",))["S"] == {"n": 2, "n_missing": 0, "n_finite": 2,
                                                         "n_unique": 2}


def test_an_object_json_cannot_hold_is_refused_and_nothing_is_written(tmp_path):
    """Without `.tolist()` an object reaches json as is, which refuses it (fails closed)."""
    class Opaque:
        def item(self):
            return 1.0
    with pytest.raises(TypeError, match=r"^Opaque is not JSON serializable and has no \.tolist\(\)"):   # py3.14 adds a note
        write_record(tmp_path / "r.json", {**GOOD, "o": Opaque()}, require=("S",))
    assert list(tmp_path.iterdir()) == []
