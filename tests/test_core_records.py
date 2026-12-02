"""core/records.py: the writer refuses empty, non-finite and constant required values (LESSONS.md 2)."""
import json
import math

import pytest

from core.records import RecordRefused, populated, write_record

pytestmark = pytest.mark.pure

GOOD = {"S": {"a": [0, 1, 3], "b": [[2, 0], [1, 1]]}, "R": {"t1": 1.9, "t2": 2.1}, "label": "x"}


def test_a_populated_record_is_written_with_its_counts(tmp_path):
    p = write_record(tmp_path / "sub" / "r.json", GOOD, require=("S", "R"))
    body = json.loads(p.read_text())
    assert body["S"] == GOOD["S"] and body["_populated"]["S"] == {"n": 7, "n_finite": 7, "n_unique": 4}
    assert not (tmp_path / "sub" / "r.json.tmp").exists()


@pytest.mark.parametrize("bad, why", [
    ({"S": []}, "empty"),
    ({"S": {"a": [], "b": {}}}, "empty"),
    ({"S": ["n/a", None]}, "empty"),
    ({"S": [1.0, math.nan]}, "NaN or inf"),
    ({"S": [1.0, math.inf]}, "NaN or inf"),
    ({"S": [0, 0, 0, 0]}, "constant"),
    ({"T": [1, 2]}, "missing"),
])
def test_refusals_write_nothing(tmp_path, bad, why):
    with pytest.raises(RecordRefused, match=why):
        write_record(tmp_path / "r.json", bad, require=("S",))
    assert not (tmp_path / "r.json").exists()


def test_constant_allowed_only_when_named():
    assert populated({"S": [0, 0]}, ("S",), allow_constant=("S",))["S"]["n_unique"] == 1
    assert populated({"S": 0}, ("S",))["S"]["n"] == 1            # one value is not "constant"


def test_dotted_paths_and_numpy_like_values():
    class Arr:                                                    # stands in for numpy, no import
        def __init__(self, v):
            self.v = v

        def tolist(self):
            return self.v
    assert populated({"x": {"y": Arr([1.0, 2.0])}}, ("x.y",))["x.y"]["n"] == 2
    with pytest.raises(RecordRefused, match="missing"):
        populated({"x": {"y": 1}}, ("x.z",))


def test_a_record_that_checks_nothing_is_refused(tmp_path):
    with pytest.raises(RecordRefused, match="at least one"):
        write_record(tmp_path / "r.json", GOOD, require=())
    with pytest.raises(RecordRefused, match="reserved"):
        write_record(tmp_path / "r.json", {**GOOD, "_populated": {}}, require=("S",))
