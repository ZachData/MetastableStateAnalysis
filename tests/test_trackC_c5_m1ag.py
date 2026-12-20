"""C5 M1ag (`trackC_writeup/c5_m1ag.py`): the matched scale, the per-draw label and the window reading."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1ag as ag  # noqa: E402


def test_scale_matches_sum_or_mean():
    e = np.array([0.5, 1.0, 1.5])
    s = ag.scale_for("T", e, target_sum=6.0, target_mean=None)
    assert np.isclose((s * e).sum(), 6.0)
    s = ag.scale_for("E", e, target_sum=None, target_mean=0.8)
    assert np.isclose((s * e).mean(), 0.8)
    assert ag.scale_for("1", e, None, None) == 1.0
    with pytest.raises(ag.Refused):
        ag.scale_for("T", np.zeros(2), 1.0, 1.0)
    with pytest.raises(ag.Refused):
        ag.scale_for("x", e, 1.0, 1.0)


def test_draw_label_bars():
    assert ag.draw_label(0.5, 0.12) == "local"            # < 0.25 × 0.5
    assert ag.draw_label(0.5, -0.12) == "local"
    assert ag.draw_label(0.5, 0.125) == "in between"
    assert ag.draw_label(0.5, 0.25) == "not local"        # ≥ 0.5 × 0.5
    assert ag.draw_label(0.5, -0.3) == "not local"


def test_window_reading():
    assert ag.window_reading(["local"] * 48)[0] == "local"
    lab, n = ag.window_reading(["local"] * 40 + ["in between"] * 8)
    assert lab == "draw-dependent" and n == {"local": 40, "in between": 8, "not local": 0}


def test_design_constants():
    assert ag.STEPS == (4000,) and ag.DRAWS == 8 and ag.SEEDS == (0, 1, 4)
    assert ag.WINDOWS == {"A3-6": ("A", (3, 6)), "A0-6": ("A", (0, 6))}
    assert (ag.LOCAL_REL, ag.NOTLOCAL_REL) == (0.25, 0.5)
