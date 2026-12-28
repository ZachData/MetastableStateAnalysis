"""`trackC_writeup/c5_mean_late.py`: the unread floor and the tally over read seeds."""
import numpy as np
import pytest

from trackC_writeup import c5_mean_late as ml

pytestmark = pytest.mark.pure


def test_cell_is_unread_under_the_floor():
    assert ml.cell(np.zeros(4))["label"] == "unread"
    assert ml.cell(np.zeros(5))["label"] == "aligned"
    assert ml.cell(np.ones(5))["label"] == "not aligned"


def test_tally_needs_seven_read_seeds():
    six = {s: "aligned" for s in range(1, 7)}
    assert ml.tally_read({**six, 7: "unread", 8: "unread", 9: "unread"})["label"] == "no tally"
    assert ml.tally_read({**six, 7: "aligned", 8: "unread", 9: "unread"})["label"] == "basis-aligned"
    assert ml.tally_read({s: "not aligned" for s in range(1, 10)})["label"] == "not basis-aligned"


def test_an_unread_cell_is_writable(tmp_path):
    """PR #496's review: a cell under MIN_FALLS carried a None fraction, which the writer refuses."""
    from core.records import write_record
    write_record(tmp_path / "r.json", {"per_seed": {"1": {"2000": ml.cell(np.array([0.1, 0.2]))}}},
                 require=["per_seed"])
