"""S4′'s per-transition rule and trainer pieces (`trackS_subspace/s4p.py`, `s4p_train.py`)."""
import math

import numpy as np
import pytest

from trackS_subspace import s4p
from trackS_subspace import s4p_train as tr

pytestmark = pytest.mark.pure


def test_gate_cell_conditions():
    base = [0.0] * 30 + [0.1] * 10            # 30 open
    planted = {0.5: [0.0] * 30 + [0.1] * 10, 1.0: [0.1] * 15 + [0.0] * 15 + [0.1] * 10}
    c = s4p.gate_cell(base, planted, null_rate=0.0)
    assert c["open"] == 30 and c["dose_seen"] == 1.0 and c["gated"] and c["rate"] == pytest.approx(0.25)
    assert c["turned"]["1"] == pytest.approx(0.5)
    c = s4p.gate_cell(base, planted, null_rate=0.06)
    assert not c["gated"] and c["fails"] == ["null"]
    c = s4p.gate_cell([0.1] * 40, {1.0: [0.1] * 40}, null_rate=0.0)
    assert c["fails"] == ["open", "seen"]
    c = s4p.gate_cell(base, {2.0: [0.1] * 40}, null_rate=0.0)     # a dose above 1 does not count
    assert c["fails"] == ["seen"]


def test_gate_cell_refuses_misaligned_units():
    with pytest.raises(s4p.S4pRefused):
        s4p.gate_cell([0.0] * 3, {1.0: [0.0] * 2}, 0.0)


def test_date_read_rise_fall_and_gates():
    g = list(range(10, 110, 10))
    r = [0, 0, 0, 0.6, 0.8, 0.8, 0.8, 0.1, 0.0, 0.0]
    x = s4p.date_read(r, g, [True] * 10)
    assert x["rise"]["step"] == 40 and x["rise"]["gated_at"] == 30 and x["rise"]["status"] == "read"
    assert x["fall"]["step"] == 80 and x["fall"]["status"] == "read"
    gated = [True] * 10
    gated[2] = False
    gated[7] = False
    x = s4p.date_read(r, g, gated)
    assert x["rise"]["status"] == "refused by its gate" and x["fall"]["status"] == "refused by its gate"


def test_date_read_no_rise():
    g = list(range(5))
    assert s4p.date_read([0.05] * 5, g, [True] * 5)["rise"]["status"] == "no rise"     # P < 0.1
    assert s4p.date_read([0.9] * 5, g, [True] * 5)["rise"]["status"] == "no rise"      # first grid step
    assert s4p.date_read([0.0] * 5, g, [True] * 5)["fall"]["status"] == "no fall"


def test_stability_rule():
    rows = [{"step": s, "heldout": h} for s, h in [(0, 8.8), (100, 5.0), (2000, 4.0), (3000, 4.21), (25000, 9.0)]]
    assert tr.stability(rows) == {"unstable": True, "first_step": 3000}
    rows[3]["heldout"] = 4.19
    assert tr.stability(rows) == {"unstable": False, "first_step": None}    # after 20,000 not counted


def test_ckpt_grid():
    g = tr.ckpt_grid(75000)
    assert g[:27] == list(range(27)) and 14146 in g and 75000 in g and 600 in g and g == sorted(set(g))
    assert tr.ckpt_grid(40000)[-1] == 40000 and 39900 in tr.ckpt_grid(40000)


def test_init_loss_closed_form():
    # design-S4p "Revised at the freeze": a fresh init's loss is ln V + σ²/2, σ = 0.8 (not ln V)
    assert math.log(5000) + 0.8 ** 2 / 2 == pytest.approx(8.837, abs=1e-3)
