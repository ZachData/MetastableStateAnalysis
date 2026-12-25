import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.deps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import ts_displacement as t  # noqa: E402

SHORT = (16, 64, 256)


def test_q2_takes_the_decay_out():
    W = np.full((3, 3), 2.0)
    assert t.q2(W, W * math.exp(-t.LAM * 0.5), 0.5, 1.0) == pytest.approx(0.0, abs=1e-24)
    assert t.q2(W, W * math.exp(-t.LAM * 0.5) + 3.0, 0.5, 9.0) == pytest.approx(1.0)


def test_a_planted_rho_is_read_back_and_a_drop_is_dated():
    tab = t.calibrate(1e-3, seed=0, grid=SHORT)
    plants = np.array([0.4, 0.0])
    snaps = t.simulate(lambda i: plants if i < 64 else np.zeros(2), 1e-3, seed=1, grid=SHORT)
    rows = t.q2_rows(snaps, 1e-3, SHORT)
    drop, null = (t.rho_hat(r, tab) for r in rows)
    assert drop[0] == pytest.approx(0.4, abs=0.05) and drop[1] < 0.1
    assert t.changeover(drop, grid=SHORT) == [64, 256]
    assert t.changeover(null, grid=SHORT) == [16, 64]
    assert t.changeover([0.9, 0.9], grid=SHORT) is None


def test_the_reading_refuses_a_missing_matrix_and_names_the_late_ones():
    def rec(n_layers, end):
        m = {f"{k}.{l}": {"changeover": [256, 512], "rho_hat": [0.0] * 11} for l in range(n_layers) for k in t.KINDS}
        m["qkv.0"] = {"changeover": end, "rho_hat": [0.0] * 11}
        m.update({k: {"changeover": None, "rho_hat": [0.9] * 11} for k in t.BESIDE})
        return {"model": "pythia-70m", "grid": list(t.GRID), "matrices": m}

    assert t.reading(rec(6, [256, 512]))["words"] == "precedes the break"
    assert t.reading(rec(6, [512, 1000]))["late"] == ["qkv.0"]
    assert t.reading(rec(6, None))["words"] == "does not precede the break for 1 of 24"
    with pytest.raises(t.DispError, match="of 24"):
        t.reading(rec(5, [256, 512]))
