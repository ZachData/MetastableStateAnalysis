"""C8′ (s3i) (`c8ps3i_train.py`, `c8ps3i.py`): state I added at call time; the four-state statement; relabelling."""
import json

import numpy as np
import pytest

from trackC_writeup import c8pforeign_train as tf
from trackC_writeup import c8ps3g as g
from trackC_writeup import c8ps3i as si
from trackC_writeup import c8ps3i_train as ti

pytestmark = pytest.mark.deps  # imports the trainers' modules


def test_extend_adds_state_i_and_refuses_clashes(monkeypatch):
    monkeypatch.setattr(tf, "STATES", dict(tf.STATES))
    ti.extend()
    ti.extend()                                          # idempotent
    assert tf.STATES == {"F": 3, "G": 4, "H": 5, "I": 6}
    monkeypatch.setattr(tf, "STATES", {"F": 3, "G": 4, "H": 5, "I": 7})
    with pytest.raises(ti.C8ps3iTrainRefused):
        ti.extend()
    monkeypatch.setattr(tf, "STATES", {"F": 3, "G": 4, "H": 6})
    with pytest.raises(ti.C8ps3iTrainRefused):
        ti.extend()


def test_use_i_sets_the_trainer_s_tables(monkeypatch):
    monkeypatch.setattr(tf, "STATES", dict(tf.STATES))
    ti.extend()
    tf.use("I")
    try:
        assert tf.RUNS == ("I256", "XI_3", "XI0_3") and tf.SEED_F == 6 and tf.ROOT.name == "s3i"
        assert tf.HIGH["XI_3"] == tuple(range(257, 273)) and tf.HIGH["XI0_3"] == ()
    finally:
        tf.use("H")


def test_bind_writes_then_checks(monkeypatch, tmp_path):
    monkeypatch.setattr(tf, "ROOT_OF", lambda L: tmp_path / L)
    got = ti.bind("I256")
    assert json.loads((tmp_path / "I" / "I256" / ti.WRAPPER).read_text()) == got
    assert got == {"c8ps3i_train": ti.code_sha(), "design": "trackC_writeup/design-C8ps3i.md"}
    assert ti.bind("I256") == got
    (tmp_path / "I" / "I256" / ti.WRAPPER).write_text("{}")
    with pytest.raises(ti.C8ps3iTrainRefused):
        ti.bind("I256")


@pytest.mark.parametrize("argv", [["train", "--run", "H256"], ["--state", "I", "gate"], ["gate", "--root", "/tmp"],
                                  ["train", "--run", "XI_3", "--root", "/tmp/x"], ["check"]])
def test_main_refuses(argv):
    with pytest.raises(ti.C8ps3iTrainRefused):
        ti.main(argv)


def test_four_state_statement():
    assert si.EARLIER_LABELS == {"F": g.GRADED, "G": g.KEEPS, "H": g.KEEPS}
    assert si.four_state(g.KEEPS)["statement"] == si.MOST
    assert si.four_state(g.GRADED)["statement"] == si.SPLIT
    assert si.four_state(g.DAMPS)["statement"] == si.SPLIT
    assert si.four_state(g.KEEPS)["n_keeps"] == 3


def test_relabel_and_spearman():
    rh = {"R_h": "keeps", "S_H": 3.0, "ci_S_H": [2, 4], "robust": True, "H_against_G": "above"}
    assert si.relabel(rh) == {"R_i": "keeps", "S_I": 3.0, "ci_S_I": [2, 4], "robust": True, "I_against_G": "above"}
    assert si.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert si.spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    with pytest.raises(si.C8ps3iRefused):
        si.spearman([1, 1, 2], [1, 2, 3])


def test_roots_and_runs():
    assert si.RUNS == ("XI_3", "XI0_3") and si.REBUILD == "I256"
    assert all(si.ROOTS[r].parent.name == "s3i" for r in si.RUNS + (si.REBUILD,))
    assert si.ROOTS["XH_3"].parent.name == "s3h"
    assert np.isclose(si.v.EARLY4[0], 288)
