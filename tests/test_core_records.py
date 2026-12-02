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
