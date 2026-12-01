"""C8′ (m)'s rules (`trackC_writeup/c8pm_rules.py`): pure, synthetic inputs only (no records read)."""
import numpy as np
import pytest

from trackC_writeup import c8pm_rules as r

pytestmark = pytest.mark.deps  # the rules import trackA_force.a1a for REPO

TAUS = ("9.61e-05", "0.0001", "0.0003")
N = 64


def _S(**arms):
    return {a: {k: np.asarray(v) for k in TAUS} for a, v in arms.items()}


def _ints(seed, lo=0, hi=2, n=N):
    return np.random.default_rng(seed).integers(lo, hi + 1, n)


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


def _cal_arms(seed=0, rep_noise=True):
    base = _ints(seed, 0, 4)
    shift = _ints(seed + 50, -1, 1) if rep_noise else np.zeros(N, int)
    return dict(BKup=base + 5, BKR=base + 5 + shift, BKL=base)


def test_calibration_passes_and_reads_only_control_arms():
    out = r.calibrate(_S(**_cal_arms()), TAUS)
    assert out["checks"] == {"positive": True, "planted_null": True, "R_nonzero": True} and out["pass"]
    assert all(0 <= v <= r.PLANT_MAX for v in out["planted_null"]["share_separated"].values())
    with pytest.raises(r.C8pmRuleRefused):
        r.calibrate(_S(**_cal_arms(), BKM=_ints(3)), TAUS)


def test_identical_rerun_fails_calibration():
    """#406 finding 2: R = 0 means "beyond" would only mean "nonzero"; U1 fails and says so."""
    out = r.calibrate(_S(**_cal_arms(rep_noise=False)), TAUS)
    assert not out["checks"]["R_nonzero"] and not out["pass"]
    assert out["R_degenerate_at"] == list(TAUS)


def test_planted_null_catches_a_test_that_is_too_liberal(monkeypatch):
    S = _S(**_cal_arms())
    monkeypatch.setattr(r, "sign_flip_mc", lambda d, n=0, seed=0: 0.0)   # a broken test: always p = 0
    assert not r.calibrate(S, TAUS)["checks"]["planted_null"]


def test_replicate_that_separates_raises_the_bar_not_the_label():
    """#405 finding 1: at large n the replicate pair can separate; the read is judged against it."""
    base = _ints(1, 0, 4)
    shift = _ints(9, 0, 1)                                 # 0/1 per item, mean ≈ 0.5
    S = _S(BKup=base + 6, BKR=base + 6 - shift, BKL=base, BKM=base + shift, BKX=base + shift)
    out = r.read(S, TAUS)
    rep = out["replicate"][TAUS[0]]
    assert r.sign_flip_mc(np.asarray(S["BKup"][TAUS[0]]) - S["BKR"][TAUS[0]]) <= r.ALPHA  # it separates
    assert out["pass"] and rep["R"] > rep["mean"] > 0.3
    assert out["pairs"]["M"]["cell"] == r.A_WITHIN         # the same size as the re-run's own shift
    assert out["R_m"] == "early above late only within re-run spread"
    S["BKX"] = {k: base + 2 for k in TAUS}                 # the ratio-scale arm clears the bar
    assert r.read(S, TAUS)["R_m"].endswith("beyond re-run spread on the ratio scale only")


def test_r_m_rows():
    P = True
    assert r.r_m(False, r.A_BEYOND, r.A_BEYOND, r.NS_WITHIN).startswith("descriptive")
    assert r.r_m(P, r.B_WITHIN, r.A_BEYOND, r.NS_WITHIN) == "late above early in at least one arm"
    assert r.r_m(P, r.A_BEYOND, r.A_BEYOND, r.NS_UNDEC).endswith("on both scales, beyond re-run spread")
    assert r.r_m(P, r.A_BEYOND, r.A_WITHIN, r.NS_UNDEC).endswith("on the absolute scale only")
    assert r.r_m(P, r.NS_WITHIN, r.NS_WITHIN, r.NS_UNDEC).startswith("early and late alike")
    assert r.r_m(P, r.A_WITHIN, r.NS_WITHIN, r.NS_UNDEC) == "early above late only within re-run spread"
    assert r.r_m(P, r.NS_UNDEC, r.NS_WITHIN, r.NS_UNDEC) == "mixed: no label"
    assert r.r_m(P, "mixed", r.A_BEYOND, r.NS_UNDEC) == "mixed: no label"


def test_every_mx_cell_is_routed_for_the_one_scale_rows():
    """LESSONS 11 (#404): a row split on a new pair is tested on every label that pair can take,
    for both arms (#406, finding 4: the BKX-only rows were unnamed)."""
    for other in r.NS_ANY:
        for mx in r.A_ANY + r.B_ANY + r.NS_ANY + ("mixed",):
            m_only = r.r_m(True, r.A_BEYOND, other, mx)
            assert ("BKX separated from neither" in m_only) == (mx in r.NS_ANY)
            assert ("absolute size only" in m_only) == (mx in r.A_ANY)
            x_only = r.r_m(True, other, r.A_BEYOND, mx)
            assert ("BKM separated from neither" in x_only) == (mx in r.NS_ANY)
            assert ("ratio-scale size only" in x_only) == (mx in r.B_ANY)


def test_ts_uses_the_three_run_bar():
    base = _ints(2, 0, 3)
    shift = _ints(7, -1, 1)
    S = _S(BKup=base + 6, BKR=base + 6 + shift, BKL=base, BKM=base + 4, BKX=base + 4)
    out = r.read(S, TAUS)
    assert out["R_m"].endswith("on both scales, beyond re-run spread")
    for k in TAUS:
        assert out["TS"]["per_tau"][k]["R"] == pytest.approx(r.TS_SCALE * out["R"][k])
    assert out["R_ts"] == "timing contrast above size contrast (32 updates vs ≈ 6 % step)"  # 4 vs 2
    S["BKX"]["0.0003"] = base                                             # one τ differs
    assert r.read(S, TAUS)["R_m"] == "mixed: no label"


def test_bkr_sets_r_and_bkd_is_only_beside():
    """D5 (b), the user's: R from the data-order replicate BKR; the same-order BKD is described only."""
    assert r.REP_PAIR == ("BKup", "BKR") and r.states("BKR") == r.states("BKup")
    arms = _cal_arms()
    no_bkd = r.calibrate(_S(**arms), TAUS)
    assert no_bkd["beside_same_order"] is None
    with_bkd = r.calibrate(_S(**arms, BKD=arms["BKup"]), TAUS)          # an identical same-order re-run
    assert with_bkd["pass"] and with_bkd["R"] == no_bkd["R"]              # it moves neither R nor a check
    assert all(v["R"] == 0 for v in with_bkd["beside_same_order"].values())
