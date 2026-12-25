"""trackC_writeup/x13e.py: the trend baseline on planted logs, the fallback's family and the four-condition labels."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.pure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trackC_writeup import x13e as x  # noqa: E402


def _logs(n=60, slope=-0.05, spike_at=None, factor=1.0):
    loss = {s: 6.0 + slope * s for s in range(1, n + 1)}
    gn = {s: math.exp(2.0 + slope * s) for s in range(1, n + 1)}       # falls 5 % an update
    if spike_at:
        gn[spike_at] *= factor
    return loss, gn


def test_theil_sen_follows_a_line_and_ignores_a_spike():
    y = [2.0 - 0.1 * i for i in range(8)]
    assert x.theil_sen_next(y) == pytest.approx(1.2)
    y[3] += 5.0
    assert x.theil_sen_next(y) == pytest.approx(1.2)


def test_a_spike_on_a_falling_gradient_is_found_where_the_median_baseline_misses_it():
    loss, gn = _logs(spike_at=30, factor=1.6)                           # 1.6× on a fall of 5 % an update
    trend = x.Detector(x.residuals_trend, 0.16, 1.5)
    old = x.Detector(x.residuals_u1, 0.16, 1.5)
    assert trend.events((loss, gn), 30)[1]
    assert not old.events((loss, gn), 30)[1]                            # g/median = 1.6·exp(-0.225) = 1.28
    assert not any(trend.events((loss, gn), s)[1] for s in range(10, 60) if s != 30)


def test_plant_finds_every_position_on_a_smooth_fall():
    loss, gn = _logs()
    det = x.Detector(x.residuals_trend, 0.16, 1.5)
    r = x.plant(det, loss, gn, None, (20, 36), None)
    assert r == {"positions": 16, "share_loss": 1.0, "share_grad": 1.0}


def test_constants_are_placed_on_the_residuals():
    rng = np.random.default_rng(0)
    loss = {s: 3.0 + 0.001 * rng.standard_normal() for s in range(1, 400)}
    gn = {s: math.exp(0.2 * rng.standard_normal()) for s in range(1, 400)}
    c = x.constants_trend(loss, gn, (1, 399))
    assert c["delta_L"] == 0.02                                        # the floor
    assert c["sigma_g"] > 0.2 and c["kappa"] > math.exp(6 * 0.2)       # the line's own error adds to the noise


def test_fallback_family_and_four_condition_labels():
    ok = {"share_loss": 1.0, "share_grad": 0.95}
    bad = {"share_loss": 1.0, "share_grad": 0.5}
    keys = ["F:A0 @t", "Fp:A0p @t", "BP:BK @t"]
    assert x.family_after_plant({k: ok for k in keys}) == x.r8.CONDITIONS
    assert x.family_after_plant({keys[0]: ok, keys[1]: ok, keys[2]: bad}) == x.FOUR
    assert x.family_after_plant({keys[0]: bad, keys[1]: ok, keys[2]: bad}) is None

    def c(has, b=0.1, refused=False):
        return {"has_event": has, "background": {"b": b, "refused": refused}}

    all4 = {k: c(True) for k in x.FOUR}
    assert x.label(all4, True) == "marked"
    assert x.label({**all4, "Ft": c(False)}, True) == "marked at ≥ half the peak"
    assert x.label({k: c(False) for k in x.FOUR}, True) == "silent"
    assert x.label({**all4, "Fp": c(False)}, True) == "mixed"
    assert x.label({k: c(True, 0.9) for k in x.FOUR}, True) == "mixed"  # Π over the bar
    assert x.label({**all4, "F": c(True, refused=True)}, True) == "refused"
