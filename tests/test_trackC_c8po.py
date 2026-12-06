"""C8′ (o) (`design-C8po.md`): the shared-step columns, the sign cell, R_o, and the read on synthetic
counts, including a pure age effect that matched offsets read as "early above" and shared steps do not."""
import numpy as np
import pytest

from trackC_writeup import c8pm_rules as rm
from trackC_writeup import c8po_rules as ro

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

A, B, NS, MX = ro.A, ro.B, ro.NS, ro.MIXED
EARLY = ("BKup", "BKR", "BKD", "BKM", "BKX", "BKM_R", "BKX_R")
LATE = ("BKL", "BKL_R")


def test_steps_and_shared_columns():
    for arm in EARLY:
        assert ro.steps(arm) == (280, 288, 304, 320, 336, 352)
        assert ro._cols(arm, ro.SHARED) == [3, 4, 5]
        assert ro.at_offsets(arm, (64, 80, 96)) == ro.SHARED
    for arm in LATE:
        assert ro.steps(arm) == (312, 320, 336, 352, 368, 384)
        assert ro._cols(arm, ro.SHARED) == [1, 2, 3]
        assert ro.at_offsets(arm, (32, 48, 64)) == ro.SHARED
    with pytest.raises(ro.C8poRuleRefused, match="no state"):
        ro._cols("BKL", (304,))


def test_s_over_sums_the_named_columns_and_refuses_a_bad_shape():
    C = {"BKL": {"t": np.arange(12).reshape(2, 6)}}
    assert ro.s_shared(C, "BKL", "t").tolist() == [1 + 2 + 3, 7 + 8 + 9]
    assert ro.s_six(C, "BKL", "t").tolist() == [15, 51]
    with pytest.raises(ro.C8poRuleRefused, match="shape"):
        ro.s_shared({"BKL": {"t": np.zeros((2, 3))}}, "BKL", "t")


def test_sign_cell_and_over_tau():
    assert ro.sign_cell(np.ones(40), 2000)["cell"] == A
    assert ro.sign_cell(-np.ones(40), 2000)["cell"] == B
    assert ro.sign_cell(np.zeros(40), 2000)["cell"] == NS
    assert ro.sign_cell(np.r_[np.ones(20), -np.ones(20)], 2000)["cell"] == NS
    assert ro.over_tau({"a": A, "b": A}) == A and ro.over_tau({"a": A, "b": NS}) == MX


@pytest.mark.parametrize("ok, cells, want", [
    (False, dict(M=A, X=A, M_R=A, X_R=A), ro.CHECK_FAILED),
    (True, dict(M=A, X=A, M_R=A, X_R=B), ro.LATE),
    (True, dict(M=A, X=A, M_R=A, X_R=A), ro.BOTH),
    (True, dict(M=A, X=A, M_R=A, X_R=NS), ro.KUP_ONLY),
    (True, dict(M=MX, X=A, M_R=A, X_R=A), ro.R_ONLY),
    (True, dict(M=A, X=NS, M_R=NS, X_R=A), ro.NOT_SHOWN),
    (True, dict(M=MX, X=MX, M_R=MX, X_R=MX), ro.NOT_SHOWN),
])
def test_r_o_table(ok, cells, want):
    assert ro.r_o(ok, cells) == want
    assert ro.word(want) == ("timing" if want == ro.BOTH else "timing or age")


def _C(rng, timing, age, k=256, grow=None):
    """Counts per arm, τ, item, state: Poisson(base + age(step) + timing(arm) + grow(arm) × offset).
    ``grow`` > 0 breaks A-fade: the arm's added count rises with time since its overshoot."""
    grow = grow or {}
    out = {}
    for arm in EARLY + LATE:
        base = 288 if arm in LATE else 256
        st = np.array(ro.steps(arm))
        lam = 0.3 + age * np.clip((400 - st) / 120, 0, None) + timing.get(arm, 0.0) * np.ones(6) \
            + grow.get(arm, 0.0) * (st - base - 24) / 72
        out[arm] = {t: rng.poisson(np.broadcast_to(lam, (k, 6))) for t in ro.TAUS}
        assert base == st[0] - 24
    return out


@pytest.fixture
def cheap(monkeypatch):
    for k, v in (("N_PLANT", 200), ("N_FLIP_PLANT", 999)):
        monkeypatch.setattr(ro, k, v)
    # sign_cell and boot_ci bind N_FLIP / N_BOOT as defaults at import, so rebinding the constants
    # does nothing (CodeRabbit on #428, #435, #439): wrap them with cheap defaults, explicit
    # arguments (the planted null's n_boot=0) passed through
    sc, bc = ro.sign_cell, rm.boot_ci

    def sign_cell(d, n_flip=4999, seed=rm.SEED_FLIP, n_boot=500):
        return sc(d, n_flip, seed, n_boot)

    def boot_ci(d, n=500, seed=rm.SEED_BOOT):
        return bc(d, n, seed)
    monkeypatch.setattr(ro, "sign_cell", sign_cell)
    monkeypatch.setattr(rm, "boot_ci", boot_ci)


TIMING = {"BKup": 1.5, "BKR": 1.5, "BKD": 1.5}


def test_read_timing_effect_reads_both(cheap):
    res = ro.read(_C(np.random.default_rng(0), {**TIMING, "BKM": .5, "BKX": .5, "BKM_R": .5, "BKX_R": .5}, 0.0),
                  ro.TAUS)
    assert res["pass"], res["checks"]
    assert res["R_o"] == ro.BOTH and res["word"] == "timing"


def test_read_pure_age_effect_is_not_timing(cheap):
    """Counts fall with the absolute step only: matched offsets see early above, shared steps do not."""
    C = _C(np.random.default_rng(1), TIMING, 1.5)
    res = ro.read(C, ro.TAUS)
    assert res["pass"], res["checks"]
    assert res["R_o"] == ro.NOT_SHOWN and res["word"] == "timing or age"
    six = {k: ro.s_six(C, "BKM", k) - ro.s_six(C, "BKL", k).astype(float) for k in ro.TAUS}
    assert all(ro.sign_cell(d)["cell"] == A for d in six.values())
    late_win = res["beside"]["matched_offsets"]["off64-96"]["M"]["per_tau"]
    assert all(v["cell"] == A for v in late_win.values())


def test_a_fade_broken_reads_timing_with_no_timing(cheap):
    """`/challenge-pr` on #428, finding 3: with no timing term at all, an added count that grows
    after the overshoot makes the rule read BOTH and word "timing": its word rests on A-fade. The
    post hoc bound (`c8po_bound`) flags growth larger in the early arms; growth equal in every arm
    (linear, equal rises) it cannot see."""
    from trackC_writeup import c8po_bound as cb
    every = {a: 1.0 for a in EARLY + LATE}
    for grow, flagged in ((every, False), ({**every, **{a: 4.0 for a in EARLY}}, True)):
        C = _C(np.random.default_rng(6), TIMING, 0.0, grow=grow)
        res = ro.read(C, ro.TAUS)
        assert res["pass"], res["checks"]
        assert res["R_o"] == ro.BOTH and res["word"] == "timing"
        assert all(v["contradicts"] == flagged for p in cb.bound(C, ro.TAUS).values() for v in p.values())
    C0 = _C(np.random.default_rng(7), {**TIMING, "BKM": .5, "BKX": .5, "BKM_R": .5, "BKX_R": .5}, 0.0)
    assert not any(v["contradicts"] for p in cb.bound(C0, ro.TAUS).values() for v in p.values())


def test_read_late_above_and_failed_control(cheap):
    res = ro.read(_C(np.random.default_rng(2), {**TIMING, "BKL_R": .6}, 0.0), ro.TAUS)
    assert res["R_o"] == ro.LATE
    res = ro.read(_C(np.random.default_rng(3), {"BKM": .5, "BKX": .5, "BKM_R": .5, "BKX_R": .5}, 0.0), ro.TAUS)
    assert not res["checks"]["positive"] and res["R_o"] == ro.CHECK_FAILED


def test_planted_null_separates_rarely(cheap):
    res = ro.read(_C(np.random.default_rng(4), TIMING, 0.0), ro.TAUS)
    assert res["planted_null"]["pass"], res["planted_null"]


def test_read_refuses_a_missing_arm_or_other_taus(cheap):
    C = _C(np.random.default_rng(5), TIMING, 0.0, k=20)
    with pytest.raises(ro.C8poRuleRefused, match="missing"):
        ro.read({a: v for a, v in C.items() if a != "BKL_R"}, ro.TAUS)
    with pytest.raises(ro.C8poRuleRefused, match="τ"):
        ro.read(C, ro.TAUS[:2])
