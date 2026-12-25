"""C8′ (s3w) (`trackC_writeup/c8ps3w_train.py`): F256 / H256's 2 × 2 cells under (s3t)'s loop, added to
`c8ps3t_train`'s sources and table at call time without touching its rows or its pairing."""
import json

import pytest

from trackC_writeup import c8ps3t_train as tt
from trackC_writeup import c8ps3w_train as tw

pytestmark = pytest.mark.deps  # imports the trainers' modules


def test_the_table_is_f_and_h_off_diagonal_with_flat_controls():
    assert tw.RUNS == {"XFH_3": ("F256", "H256", True), "XFH0_3": ("F256", "H256", False),
                       "XHF_3": ("H256", "F256", True), "XHF0_3": ("H256", "F256", False)}
    assert tw.CONTROL == {"XFH_3": "XFH0_3", "XHF_3": "XHF0_3"}
    tw.check_table()
    assert tw.SOURCES["H256"][1] == "f609d5c3ec48"
    assert tw.SOURCES["H256"][0].parts[-3:] == ("s3h", "H256", "state256.pt")


@pytest.mark.parametrize("bad", [
    {"XFH_3": ("F256", "H256", True), "XFH0_3": ("F256", "H256", True),          # control at the high rate
     "XHF_3": ("H256", "F256", True), "XHF0_3": ("H256", "F256", False)},
    {"XFH_3": ("F256", "H256", True), "XFH0_3": ("F256", "G256", False),         # control on other sources
     "XHF_3": ("H256", "F256", True), "XHF0_3": ("H256", "F256", False)},
    {"XFH_3": ("F256", "G256", True), "XFH0_3": ("F256", "G256", False),         # not F/H
     "XHF_3": ("G256", "F256", True), "XHF0_3": ("G256", "F256", False)},
    {"XFH_3": ("F256", "H256", True), "XFH0_3": ("F256", "H256", False),         # not opposite
     "XHF_3": ("F256", "H256", True), "XHF0_3": ("F256", "H256", False)}])
def test_check_table_refuses(bad):
    with pytest.raises(tw.C8ps3wTrainRefused):
        tw.check_table(bad, tw.CONTROL)


def test_extend_adds_sources_and_rows_and_leaves_the_pairing(monkeypatch):
    monkeypatch.setattr(tt, "RUNS", dict(tt.RUNS))
    monkeypatch.setattr(tt, "SOURCES", dict(tt.SOURCES))
    tw.extend()
    tw.extend()                                                 # idempotent
    assert tt.RUNS["XHF_3"] == ("H256", "F256", True) and tt.RUNS["XFG_3"] == ("F256", "G256", True)
    assert tt.SOURCES["H256"] == tw.SOURCES["H256"] and "G256" in tt.SOURCES
    assert tt.CONTROL == {"XFG_3": "XFG0_3", "XGF_3": "XGF0_3"}
    tt.check_table()
    assert tt.rate("XFH_3", 260) == 1.58 and tt.rate("XFH0_3", 260) == 1.0 and tt.rate("XHF_3", 273) == 1.0
    assert tt.saves("XHF0_3") == (280, 288, 304, 320, 336, 352)
    assert tt.saves("XHF_3") == (272, 280, 288, 304, 320, 336, 352)


@pytest.mark.parametrize("where,row", [("RUNS", ("XHF_3", ("F256", "H256", True))),
                                       ("SOURCES", ("H256", (tt.HDD / "x.pt", "000000000000")))])
def test_extend_refuses_a_clash(monkeypatch, where, row):
    monkeypatch.setattr(tt, "RUNS", dict(tt.RUNS))
    monkeypatch.setattr(tt, "SOURCES", dict(tt.SOURCES))
    getattr(tt, where)[row[0]] = row[1]
    with pytest.raises(tw.C8ps3wTrainRefused):
        tw.extend()


def test_bind_writes_then_checks_the_wrapper_digest(monkeypatch, tmp_path):
    monkeypatch.setattr(tw, "ROOT", tmp_path)
    got = tw.bind("XFH_3")
    assert json.loads((tmp_path / "XFH_3" / tw.WRAPPER).read_text()) == got == {"c8ps3w_train": tw.code_sha()}
    assert tw.bind("XFH_3") == got                              # a resume
    (tmp_path / "XFH_3" / tw.WRAPPER).write_text(json.dumps({"c8ps3w_train": "000000000000"}))
    with pytest.raises(tw.C8ps3wTrainRefused):
        tw.bind("XFH_3")
    with pytest.raises(tw.C8ps3wTrainRefused):
        tw.bind("XFG_3")


@pytest.mark.parametrize("argv", [["train", "--run", "XFG_3"], ["train", "--run", "XFH_3", "--root", "/tmp/x"],
                                  ["check", "--run", "XFH_3"], ["train", "--run", "XFF_3"]])
def test_main_refuses_other_runs_and_roots(argv):
    with pytest.raises(tw.C8ps3wTrainRefused):
        tw.main(argv)


def test_main_points_the_loop_at_this_root(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(tt, "RUNS", dict(tt.RUNS))
    monkeypatch.setattr(tt, "SOURCES", dict(tt.SOURCES))
    monkeypatch.setattr(tt, "ROOT", tt.ROOT)
    monkeypatch.setattr(tw, "ROOT", tmp_path)
    monkeypatch.setattr(tt, "main", lambda a: seen.update(args=a, root=tt.ROOT) or 0)
    assert tw.main(["train", "--run", "XHF0_3"]) == 0
    assert seen == {"args": ["train", "--run", "XHF0_3", "--root", str(tmp_path)], "root": tmp_path}
    assert (tmp_path / "XHF0_3" / tw.WRAPPER).exists()
