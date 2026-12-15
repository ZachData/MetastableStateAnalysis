"""C10 X5b (`trackC_writeup/c10_x5b.py`): W3's resolvability rule and the reader's two paths (stopped at W1;
the arms read beside) on planted records."""
import json

import pytest

from tests.test_c10_u3_run import _recs
from trackC_writeup import c10_x5b as x

pytestmark = pytest.mark.pure


def _w(worst, ok):
    return {"feeds": {"probe": {"logits": worst, "hidden": worst}}, "worst": worst, "tol": x.W1_TOL, "pass": ok}


def _rec(gap, tM_G):
    r = _recs(0.5, tM_G)[x.STEP]
    r["configs"]["base"]["G"] = 4.0
    r["known"] = {"W1": _w(1e-12, True), "W2": {"model32_vs_64": _w(3e-4, False), "hook32_vs_64": _w(5e-4, False)},
                  "W3": {"unhooked": {"V": 56, "G": 4.0 + gap, "nll": 3.0}}}
    r["step"] = x.STEP
    return r


def test_w3_resolvable_only_when_the_gap_is_under_a_quarter_of_the_effect():
    w = x.w3(_rec(gap=0.01, tM_G=3.9))                    # effect ≈ 0.1, gap 0.01
    assert w["b_resolvable"] and w["gap_over_effect"] == pytest.approx(0.1, rel=0.05)
    w = x.w3(_rec(gap=0.05, tM_G=3.9))                    # gap ≈ ½ the effect
    assert not w["b_resolvable"]


def test_read_stops_when_w1_fails(tmp_path):
    rec = {"code": "x", "step": x.STEP, "configs": {}, "known": {"W1": _w(3e-6, False),
                                                                "W2": {"model32_vs_64": _w(3e-4, False),
                                                                       "hook32_vs_64": _w(5e-4, False)}},
           "stopped": "W1 failed"}
    (tmp_path / f"x5b_{x.STEP}.json").write_text(json.dumps(rec))
    r = x.read(tmp_path)
    assert r["stopped"] == "W1 failed" and "all" not in r and (tmp_path / "readings.json").exists()


def test_read_writes_the_arms_beside(tmp_path):
    (tmp_path / f"x5b_{x.STEP}.json").write_text(json.dumps(_rec(gap=0.05, tM_G=3.9)))
    r = x.read(tmp_path)
    assert r["beside_post_hoc"] and r["all"]["G"]["label"] == "lost"
    assert "not resolvable at float32" in r["members"]["G"]["label"]
    assert "nll_rise_t" in r["beside"]


def test_read_refuses_an_unfinished_record(tmp_path):
    rec = _rec(0.0, 3.9)
    rec["done"] = False
    (tmp_path / f"x5b_{x.STEP}.json").write_text(json.dumps(rec))
    with pytest.raises(x.X5bError, match="not done"):
        x.read(tmp_path)


def test_tolerances_are_the_designs():
    assert x.W1_TOL == 1e-9 and x.W3_FRAC == 0.25 and x.STEP == 143000
    assert x.OUT.name == "2026-12-15-x5b"
