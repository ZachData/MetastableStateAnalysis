"""C8′ (s2⁶) (`design-C8ps3.md` "(s2⁶)"): the plain Lanczos run, the smoothed shares, the first-steps check."""
import numpy as np
import pytest

from trackC_writeup import c8ps2s as ls

pytestmark = pytest.mark.pure


def test_stats_smoothed_shares():
    al, be = [0.0, 0.0], [1.0]                                  # Ritz values ±1, weights ½
    st = ls.stats(al, be)
    assert st["top"] == pytest.approx(1.0) and st["bottom"] == pytest.approx(-1.0)
    assert all(st[f"nu_neg_s{d}"] == pytest.approx(0.5) for d in ls.DELTAS) and st["eta_neg"] == pytest.approx(0.5)
    assert st["n_ritz_bulk"] == 0


def _row(alpha, beta, top=1.0):
    return {"alpha": alpha, "beta": beta, "top": top, "batch_sha256": "x"}


def test_read_body_check_and_pairs():
    short = {j: _row([0.0, 0.1] * 5, [1.0] * 9) for j in ls.JOBS}
    long_ = {j: _row([0.0, 0.1] * 5 + [0.0] * 5, [1.0] * 14) for j in ls.JOBS}
    for j in long_:
        long_[j]["top"] = ls.stats(long_[j]["alpha"], long_[j]["beta"])["top"]
        short[j]["top"] = long_[j]["top"]
    body = ls.read_body(long_, short)
    assert body["pass"] and set(body["pairs"]) == {"E272/T272", "E288/T288"}
    long_[("E", 288)]["alpha"][3] = 0.2                          # first steps differ from the stored run
    assert not ls.read_body(long_, short)["checks"]["first_steps_E288"]
