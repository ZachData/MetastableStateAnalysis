"""C8′ (s3t)'s diagonal re-run (`trackC_writeup/c8ps3u_train.py`): (s3f)'s cell under (s3t)'s loop, added to
`c8ps3t_train`'s table at call time without touching its control pairing."""
import json

import pytest

from trackC_writeup import c8ps3t_train as tt
from trackC_writeup import c8ps3u_train as tu

pytestmark = pytest.mark.deps  # imports the trainers' modules


def test_the_rerun_is_f_on_f_with_a_flat_control():
    assert tu.RUNS == {"XFF_3": ("F256", "F256", True), "XFF0_3": ("F256", "F256", False)}
    assert tu.CONTROL == {"XFF_3": "XFF0_3"}


def test_extend_adds_rows_and_leaves_the_pairing(monkeypatch):
    monkeypatch.setattr(tt, "RUNS", dict(tt.RUNS))
    tu.extend()
    tu.extend()                                                # idempotent
    assert tt.RUNS["XFF_3"] == ("F256", "F256", True)
    assert tt.CONTROL == {"XFG_3": "XFG0_3", "XGF_3": "XGF0_3"}
    tt.check_table()
    assert tt.rate("XFF_3", 260) == 1.58 and tt.rate("XFF0_3", 260) == 1.0
    assert tt.saves("XFF0_3") == (280, 288, 304, 320, 336, 352)


def test_extend_refuses_a_clash(monkeypatch):
    monkeypatch.setattr(tt, "RUNS", dict(tt.RUNS, XFF_3=("G256", "F256", True)))
    with pytest.raises(tu.C8ps3uTrainRefused):
        tu.extend()


def test_bind_writes_then_checks_the_wrapper_digest(monkeypatch, tmp_path):
    monkeypatch.setattr(tt, "ROOT", tmp_path)
    got = tu.bind("XFF_3")
    assert json.loads((tmp_path / "XFF_3" / tu.WRAPPER).read_text()) == got == {"c8ps3u_train": tu.code_sha()}
    assert tu.bind("XFF_3") == got                             # a resume
    (tmp_path / "XFF_3" / tu.WRAPPER).write_text(json.dumps({"c8ps3u_train": "000000000000"}))
    with pytest.raises(tu.C8ps3uTrainRefused):
        tu.bind("XFF_3")
    with pytest.raises(tu.C8ps3uTrainRefused):
        tu.bind("XFG_3")


@pytest.mark.parametrize("argv", [["train", "--run", "XFG_3"], ["train", "--run", "XFF_3", "--root", "/tmp/x"],
                                  ["check", "--run", "XFF_3"]])
def test_main_refuses_other_runs_and_roots(argv):
    with pytest.raises(tu.C8ps3uTrainRefused):
        tu.main(argv)
