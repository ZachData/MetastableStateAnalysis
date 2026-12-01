"""C8′ (m)'s rules (`trackC_writeup/c8pm_rules.py`): pure, synthetic inputs only (no records read)."""
import numpy as np
import pytest

from trackC_writeup import c8pm_rules as r

pytestmark = pytest.mark.deps  # the rules import trackA_force.a1a for REPO

TAUS = ("9.61e-05", "0.0001", "0.0003")
N = 64


def _S(**arms):
    return {a: {k: np.asarray(v) for k in TAUS} for a, v in arms.items()}


def _noise(seed, lo=0, hi=2):
    return np.random.default_rng(seed).integers(lo, hi + 1, N)


def test_sign_flip_mc_matches_exact_on_small_n():
    from trackC_writeup import c8pk_rules as pk
    for d in ([1, 2, 3, 4, 5, 6, 7], [-1, 2, 3, 4, 5, 6, 7], [1, -1, 1, -1, 1, -1, 1]):
        assert r.sign_flip_mc(d, n=200_000) == pytest.approx(pk.sign_flip(d)["p"], abs=0.003)
    assert r.sign_flip_mc([0] * 9) == 1.0
    assert r.sign_flip_mc([1] * 40) == pytest.approx(1 / (r.N_FLIP + 1))   # floor 1/(B+1)


def test_cells():
    assert r.cell(2.0, 0.001, (1.5, 2.5), 0.5) == r.A_BEYOND
    assert r.cell(2.0, 0.001, (0.4, 2.5), 0.5) == r.A_WITHIN
    assert r.cell(-2.0, 0.001, (-2.5, -1.5), 0.5) == r.B_BEYOND
    assert r.cell(-2.0, 0.001, (-2.5, -0.1), 0.5) == r.B_WITHIN
    assert r.cell(0.1, 0.3, (-0.3, 0.4), 0.5) == r.NS_WITHIN
    assert r.cell(0.1, 0.3, (-0.3, 0.9), 0.5) == r.NS_UNDEC


def test_calibration_reads_only_control_arms():
    base = _noise(0, 0, 4)
    S = _S(BKup=base + 5, BKD=base + 5, BKL=base)
    out = r.calibrate(S, TAUS)
    assert out["positive_pass"] and out["replicate"][TAUS[0]]["R"] == 0.0
    with pytest.raises(r.C8pmRuleRefused):
        r.calibrate(_S(BKup=base, BKD=base, BKL=base, BKM=base), TAUS)


def test_replicate_that_separates_raises_the_bar_not_the_label():
    """#405 finding 1: at large n the replicate pair can separate; the read is judged against it."""
    base = _noise(1, 0, 4)
    shift = np.random.default_rng(9).integers(0, 2, N)   # 0/1 per item, mean ≈ 0.5
    S = _S(BKup=base + 6, BKD=base + 6 - shift, BKL=base, BKM=base + shift, BKX=base + shift)
    out = r.read(S, TAUS)
    rep = out["replicate"][TAUS[0]]
    assert r.sign_flip_mc(np.asarray(S["BKup"][TAUS[0]]) - S["BKD"][TAUS[0]]) <= r.ALPHA  # it separates
    assert out["positive_pass"] and rep["R"] > rep["mean"] > 0.3
    assert out["pairs"]["M"]["cell"] == r.A_WITHIN       # the same size as the replicate's own shift
    assert out["R_m"] == "early above late only within run-to-run spread"
    S["BKX"] = {k: base + 2 for k in TAUS}               # one arm clears the bar, the other does not
    assert r.read(S, TAUS)["R_m"] == "mixed: no label"


def test_r_m_rows():
    P = True
    assert r.r_m(False, r.A_BEYOND, r.A_BEYOND, r.NS_WITHIN).startswith("descriptive")
    assert r.r_m(P, r.B_WITHIN, r.A_BEYOND, r.NS_WITHIN) == "late above early in at least one arm"
    assert r.r_m(P, r.A_BEYOND, r.A_BEYOND, r.NS_UNDEC).endswith("beyond run-to-run spread")
    assert r.r_m(P, r.A_BEYOND, r.NS_UNDEC, r.A_WITHIN) == "early above late at BKL's absolute size only"
    assert r.r_m(P, r.A_BEYOND, r.A_WITHIN, r.A_BEYOND) == "mixed: no label"     # X above, within
    assert r.r_m(P, r.A_BEYOND, r.NS_WITHIN, r.NS_UNDEC) == "BKM above late; BKX separated from neither"
    # (k)'s hole (CodeRabbit on #404): MX "B above" no longer lands on "separated from neither"
    for mx in r.B_ANY:
        assert r.r_m(P, r.A_BEYOND, r.NS_UNDEC, mx) == "mixed: no label"
    assert r.r_m(P, r.NS_WITHIN, r.NS_WITHIN, r.NS_UNDEC).startswith("early and late alike")
    assert r.r_m(P, r.A_WITHIN, r.NS_WITHIN, r.NS_UNDEC) == "early above late only within run-to-run spread"
    assert r.r_m(P, r.NS_UNDEC, r.NS_WITHIN, r.NS_UNDEC) == "mixed: no label"


def test_every_mx_cell_is_routed_for_the_split_rows():
    """LESSONS 11 (#404): a row split on a new pair is tested on every label that pair can take."""
    for x in (r.NS_WITHIN, r.NS_UNDEC):
        for mx in r.A_ANY + r.B_ANY + r.NS_ANY + ("mixed",):
            out = r.r_m(True, r.A_BEYOND, x, mx)
            assert ("separated from neither" in out) == (mx in r.NS_ANY)
            assert ("absolute size only" in out) == (mx in r.A_ANY)


def test_read_and_ts():
    base = _noise(2, 0, 3)
    S = _S(BKup=base + 6, BKD=base + 6, BKL=base, BKM=base + 4, BKX=base + 4)
    out = r.read(S, TAUS)
    assert out["R_m"].endswith("beyond run-to-run spread")
    assert out["pairs"]["SZ"]["cell"] == r.A_BEYOND                       # 6 − 4 = 2 > R = 0
    assert out["R_ts"] == "timing above size"                             # d_M 4 vs d_SZ 2
    S["BKD"] = {k: base + 6 for k in TAUS}
    S["BKX"]["0.0003"] = base                                             # one τ differs
    assert r.read(S, TAUS)["R_m"] == "mixed: no label"
