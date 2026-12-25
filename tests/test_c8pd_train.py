"""C8′ (d)'s trainer (`trackC_writeup/c8pd_train.py`): grid E, the loss window, the resume check's comparator."""
import json

import numpy as np
import pytest

from trackC_writeup import c8pd_train as t

pytestmark = pytest.mark.pure


def test_grid_e():
    g = t.GRID_E
    assert len(g) == 65 and g[0] == 1032 and g[-1] == 4000 and 2000 in g and 2048 in g
    assert all(b - a == 32 for a, b in zip(g, g[1:]) if b < 2000)   # 1992 -> 2000 is 8: 2000 is off the 32-grid
    assert all(b - a == 64 for a, b in zip(g, g[1:]) if a >= 2064 and b < 4000)   # 2000, 2048, 2064; 3984 -> 4000 is 16


def test_ft_losses_last_line_per_update(tmp_path):
    lines = [{"segment": {"from": 0}}] + [{"step": s, "loss": 10.0 - s / 1000} for s in range(1, 501)]
    lines += [{"segment": {"from": 480}}] + [{"step": s, "loss": 5.0} for s in range(481, 1001)]
    (tmp_path / "train_log.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    L = t.ft_losses(tmp_path)
    assert len(L) == 1000 and L[480] == 5.0 and L[0] == pytest.approx(9.999)
    (tmp_path / "train_log.jsonl").write_text("\n".join(json.dumps(x) for x in lines[:400]))
    with pytest.raises(t.C8pdRefused):
        t.ft_losses(tmp_path)


def test_first_bad_indexes_updates():
    flat = [4.0] * 1200
    assert t.first_bad(flat) is None
    bad = flat[:1100] + [100.0] * 60
    fb = t.first_bad(bad)
    assert fb == 1101                     # update 1101 is losses[1100], the first of the run


def test_bit_equal_ignores_extra_buffers():
    a = {"w": np.ones(3, np.float32), "buf": np.zeros(2)}
    assert t.bit_equal(a, {"w": np.ones(3, np.float32)})["equal"]
    assert not t.bit_equal(a, {"w": np.ones(3, np.float32) * 2})["equal"]
    assert not t.bit_equal(a, {"v": np.ones(3)})["equal"]
