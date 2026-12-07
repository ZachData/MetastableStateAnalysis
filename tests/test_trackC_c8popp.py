"""C8′ (o″) (`design-C8popp.md`): BK_R's columns, R_o″'s table, and the read on synthetic counts on two
data orders: timing on both reads BOTH, timing on one order only reads that order, a pure age effect
reads not shown, and a failed control on either order makes the read descriptive."""
import numpy as np
import pytest

from trackC_writeup import c8pm_rules as rm
from trackC_writeup import c8po_rules as ro
from trackC_writeup import c8pop_rules as rp
from trackC_writeup import c8popp_rules as rq

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

A, B, NS, MX = ro.A, ro.B, ro.NS, ro.MIXED
ARMS = rq.ARMS_K + rq.ARMS_R
LATE = ("BKL", "BKL_R")


def test_bkr_states_hold_both_arms_and_bk_columns():
    for arm in ARMS:
        assert set(ro.steps(arm)) <= set(rq.BKR_STATES)
    assert set(rp.BK_STATES) <= set(rq.BKR_STATES)
    CBR = {"t": np.tile(np.array(rq.BKR_STATES), (2, 1))}
    assert rq.bk_cols(CBR)["t"][0].tolist() == list(rp.BK_STATES)
    with pytest.raises(rq.C8poppRuleRefused, match="shape"):
        rq.bk_cols({"t": np.zeros((2, 7))})


@pytest.mark.parametrize("ok, cells, want", [
    (False, dict(M_e=A, X_e=A, M_eR=A, X_eR=A), rq.CHECK_FAILED),
    (True, dict(M_e=A, X_e=A, M_eR=A, X_eR=B), rq.LATE),
    (True, dict(M_e=A, X_e=A, M_eR=A, X_eR=A), rq.BOTH),
    (True, dict(M_e=A, X_e=NS, M_eR=A, X_eR=A), rq.R_ONLY),
    (True, dict(M_e=A, X_e=A, M_eR=MX, X_eR=A), rq.KUP_ONLY),
    (True, dict(M_e=NS, X_e=A, M_eR=A, X_eR=NS), rq.NOT_SHOWN),
])
def test_r_opp_table(ok, cells, want):
    assert rq.r_opp(ok, cells) == want


def _C(rng, timing, age, k=256):
    """Twin counts Poisson(0.3 + age(step)) on each order; each arm its order's twin's λ + timing."""
    def lam(st):
        return 0.3 + age * np.clip((400 - np.asarray(st)) / 120, 0, None)
    C = {}
    for arm in ARMS:
        st = np.array(ro.steps(arm))
        C[arm] = {t: rng.poisson(np.broadcast_to(lam(st) + timing.get(arm, 0.0), (k, 6))) for t in rq.TAUS}
    CB = {t: rng.poisson(np.broadcast_to(lam(rp.BK_STATES), (k, len(rp.BK_STATES)))) for t in rq.TAUS}
    CBR = {t: rng.poisson(np.broadcast_to(lam(rq.BKR_STATES), (k, len(rq.BKR_STATES)))) for t in rq.TAUS}
    return C, CB, CBR


@pytest.fixture
def cheap(monkeypatch):
    monkeypatch.setattr(rp, "N_PLANT", 200)
    monkeypatch.setattr(rp, "N_FLIP_PLANT", 999)
    sc, bc = ro.sign_cell, rm.boot_ci

    def sign_cell(d, n_flip=4999, seed=rm.SEED_FLIP, n_boot=500):
        return sc(d, n_flip, seed, n_boot)

    def boot_ci(d, n=500, seed=rm.SEED_BOOT):
        return bc(d, n, seed)
    monkeypatch.setattr(ro, "sign_cell", sign_cell)
    monkeypatch.setattr(rm, "boot_ci", boot_ci)


POS = {"BKup": 1.5, "BKD": 1.5, "BKR": 1.5}
EARLY_K = {"BKM": .5, "BKX": .5}
EARLY_R = {"BKM_R": .5, "BKX_R": .5}


def test_both_orders(cheap):
    res = rq.read(*_C(np.random.default_rng(0), {**POS, **EARLY_K, **EARLY_R}, 0.0), rq.TAUS)
    assert res["pass"], res["checks"]
    assert res["R_opp"] == rq.BOTH and res["R_age_R"] == rp.AGE_FLAT
    assert all(v["cell"] == A for v in res["beside"]["six_offset_D_R"]["M_eR"]["per_tau"].values())


def test_one_order_only(cheap):
    assert rq.read(*_C(np.random.default_rng(1), {**POS, **EARLY_K}, 0.0), rq.TAUS)["R_opp"] == rq.KUP_ONLY
    assert rq.read(*_C(np.random.default_rng(2), {**POS, **EARLY_R}, 0.0), rq.TAUS)["R_opp"] == rq.R_ONLY


def test_pure_age_is_not_shown(cheap):
    res = rq.read(*_C(np.random.default_rng(3), POS, 1.5), rq.TAUS)
    assert res["pass"] and res["R_opp"] == rq.NOT_SHOWN and res["R_age_R"] == rp.AGE_FALLS


def test_failed_control_on_either_order(cheap):
    no_bkr = {k: v for k, v in POS.items() if k != "BKR"}
    res = rq.read(*_C(np.random.default_rng(4), {**no_bkr, **EARLY_K, **EARLY_R}, 0.0), rq.TAUS)
    assert not res["checks"]["R"]["checks"]["positive"] and res["R_opp"] == rq.CHECK_FAILED
    assert res["checks"]["K"]["pass"]


def test_late_above_and_refusals(cheap):
    C, CB, CBR = _C(np.random.default_rng(5), {**POS, "BKL_R": .8}, 0.0)
    assert rq.read(C, CB, CBR, rq.TAUS)["R_opp"] == rq.LATE
    with pytest.raises(rq.C8poppRuleRefused, match="missing"):
        rq.read({a: v for a, v in C.items() if a != "BKX_R"}, CB, CBR, rq.TAUS)


def test_trainer_saves_every_state_the_rule_reads_and_runs_flat():
    from trackC_writeup import c8popp_train as pt
    assert tuple(pt.SAVES) == rq.BKR_STATES
    assert all(pt.rate(s) == 1.0 for s in range(257, 385))
    with pytest.raises(pt.C8poppTrainRefused):
        pt.rate(385)
