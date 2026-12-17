"""C8′ (s3t)'s trainer (`trackC_writeup/c8ps3t_train.py`): the table (the 2 × 2's off-diagonal cells and their flat
controls), the rates and saves, and the guards."""
import pytest

from trackC_writeup import c8ps3t_train as tt

pytestmark = pytest.mark.deps  # imports the trainers' modules, as (s3m)'s


def test_table_is_the_off_diagonal_pair_with_flat_controls():
    tt.check_table()
    assert tt.CONTROL == {"XFG_3": "XFG0_3", "XGF_3": "XGF0_3"}
    assert tt.RUNS["XFG_3"][:2] == ("F256", "G256") and tt.RUNS["XGF_3"][:2] == ("G256", "F256")
    assert set(tt.SOURCES) == {"F256", "G256"}
    assert tt.SOURCES["F256"][1] == "1b50632026ff" and tt.SOURCES["G256"][1] == "2fcad48e4259"


def test_rates_and_saves_match_the_design_table():
    for run, (_, _, hi) in tt.RUNS.items():
        assert tt.rate(run, 257) == (1.58 if hi else 1.0) and tt.rate(run, 272) == (1.58 if hi else 1.0)
        assert tt.rate(run, 273) == 1.0 and tt.rate(run, 352) == 1.0
        for s in (256, 353):
            with pytest.raises(tt.C8ps3tTrainRefused):
                tt.rate(run, s)
        assert tt.saves(run) == ((272,) if hi else ()) + (280, 288, 304, 320, 336, 352)
    with pytest.raises(tt.C8ps3tTrainRefused):
        tt.rate("XM_3", 260)


def test_check_table_refuses_a_mismatched_control(monkeypatch):
    bad = dict(tt.RUNS, XFG0_3=("G256", "F256", False))
    monkeypatch.setattr(tt, "RUNS", bad)
    with pytest.raises(tt.C8ps3tTrainRefused):
        tt.check_table()


def test_check_table_refuses_a_diagonal_cell(monkeypatch):
    bad = dict(tt.RUNS, XGF_3=("F256", "F256", True), XGF0_3=("F256", "F256", False))
    monkeypatch.setattr(tt, "RUNS", bad)
    with pytest.raises(tt.C8ps3tTrainRefused):
        tt.check_table()
