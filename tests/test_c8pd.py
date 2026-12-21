"""C8′ (d)'s reader (`trackC_writeup/c8pd.py`): the joined grid and R1's labels (pure)."""
import numpy as np
import pytest

from trackC_writeup import c4pdf_rules as rl
from trackC_writeup import c8pd as r

pytestmark = pytest.mark.pure


def test_joined_states():
    s2, s4 = r.joined_states(2000), r.joined_states(4000)
    assert s2[:77] == list(rl.GRID_D) and s2[-1] == 2000 and len(s2) == 77 + 32
    assert s4[-1] == 4000 and len(s4) == 77 + 65 and 2048 in s4 and s4 == sorted(set(s4))
    with pytest.raises(r.C8pdReadRefused):
        r.joined_states(3000)


def _mat(on, states, n=6):
    m = np.zeros((len(states), n), int)
    for i, s in enumerate(states):
        if on(s):
            m[i, 3] = 5                       # transition T3 violated by 5 of 7: outside {T1, T2}
    return m


def test_r1_ends_and_runs_to():
    st = r.joined_states(2000)
    m = _mat(lambda s: 784 <= s <= 1224, st)
    lab = r.r1_label(rl.transient(m, st), st, 2000)
    assert lab["label"] == "ends" and lab["onset"] == 784 and lab["end"] == 1224 and lab["ends_in"] == [1224, 1256]
    m = _mat(lambda s: s >= 784, st)
    assert r.r1_label(rl.transient(m, st), st, 2000)["label"] == "runs to 2000"
    m = _mat(lambda s: 784 <= s <= 1000 or 1512 <= s <= 1640, st)
    lab = r.r1_label(rl.transient(m, st), st, 2000)
    assert lab["end"] == 1000 and lab["later_runs"] == [[1512, 1640]]
    assert r.r1_label(rl.transient(np.zeros((len(st), 6), int), st), st, 2000)["label"] == "no transient"


def test_joint_and_counts():
    assert r.joint({"a": "ends", "b": "ends"}) == "ends" and r.joint({"a": "ends", "b": "runs to 4000"}) == "mixed"
    m = np.array([[7, 7, 0, 2], [1, 0, 1, 1]])
    assert r.outside_counts(m) == [9, 2]     # indices 0 and 3 count; 1 and 2 (T1, T2) do not
