"""C8′ (n2) (`design-C8pn2.md`): R_n2's table, and the read on synthetic counts on the third order: timing
reads THIRD, a pure age effect reads not shown with the age term falling, late-above reads LATE, a
failed control makes the read descriptive, and the beside block's spread is the three orders' means."""
import numpy as np
import pytest

from trackC_writeup import c8pm_rules as rm
from trackC_writeup import c8po_rules as ro
from trackC_writeup import c8pop_rules as rp
from trackC_writeup import c8pn2_rules as r3
from trackC_writeup import c8popp_rules as rq

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

A, B, NS, MX = ro.A, ro.B, ro.NS, ro.MIXED


@pytest.mark.parametrize("ok, cell, want", [
    (False, A, r3.CHECK_FAILED), (True, B, r3.LATE), (True, A, r3.THIRD),
    (True, NS, r3.NOT_SHOWN), (True, MX, r3.NOT_SHOWN)])
def test_r_n2_table(ok, cell, want):
    assert r3.r_n2(ok, cell) == want


def _C3(rng, timing, age, k=256):
    """BK_3 Poisson(0.3 + age(step)); each arm the twin's λ at its states + timing."""
    def lam(st):
        return 0.3 + age * np.clip((400 - np.asarray(st)) / 120, 0, None)
    C3 = {}
    for arm, name in r3.NAME.items():
        st = np.array(ro.steps(name))
        C3[arm] = {t: rng.poisson(np.broadcast_to(lam(st) + timing.get(arm, 0.0), (k, 6))) for t in r3.TAUS}
    CB3 = {t: rng.poisson(np.broadcast_to(lam(rq.BKR_STATES), (k, len(rq.BKR_STATES)))) for t in r3.TAUS}
    return C3, CB3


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


def test_arm_states_and_names():
    assert ro.steps("BKM") == ro.steps("BKup") and set(ro.steps("BKL")) <= set(rq.BKR_STATES)
    assert set(ro.steps("BKM")) <= set(rq.BKR_STATES)
    from trackC_writeup import c8pn2_train as t3
    for arm, name in r3.NAME.items():
        assert set(ro.steps(name)) <= set(t3.SAVES[arm])
    assert t3.SAVES["BK_3"] == rq.BKR_STATES


def test_timing_reads_third(cheap):
    res = r3.read(*_C3(np.random.default_rng(0), {"BKup_3": 1.5, "BKM_3": .5}, 0.0), r3.TAUS)
    assert res["pass"], res["checks"]
    assert res["R_n2"] == r3.THIRD and res["R_age_3"] == rp.AGE_FLAT


def test_pure_age_not_shown(cheap):
    res = r3.read(*_C3(np.random.default_rng(1), {"BKup_3": 1.5}, 1.5), r3.TAUS)
    assert res["pass"] and res["R_n2"] == r3.NOT_SHOWN and res["R_age_3"] == rp.AGE_FALLS


def test_late_above(cheap):
    res = r3.read(*_C3(np.random.default_rng(2), {"BKup_3": 1.5, "BKL_3": .8}, 0.0), r3.TAUS)
    assert res["R_n2"] == r3.LATE


def test_failed_control_is_descriptive(cheap):
    res = r3.read(*_C3(np.random.default_rng(3), {"BKM_3": .5}, 0.0), r3.TAUS)
    assert not res["checks"]["checks"]["positive"] and res["R_n2"] == r3.CHECK_FAILED


def test_refusals():
    C3, CB3 = _C3(np.random.default_rng(4), {}, 0.0, k=8)
    with pytest.raises(r3.C8pn2RuleRefused, match="missing"):
        r3.read({a: v for a, v in C3.items() if a != "BKup_3"}, CB3, r3.TAUS)
    with pytest.raises(r3.C8pn2RuleRefused, match="τ"):
        r3.read(C3, CB3, r3.TAUS[:1])
    bad = {**C3, "BKM_3": {t: np.zeros((8, 5)) for t in r3.TAUS}}
    with pytest.raises(r3.C8pn2RuleRefused, match="shape"):
        r3.read(bad, CB3, r3.TAUS)


def test_beside_spread(cheap):
    rng = np.random.default_rng(5)
    D = {o: {t: rng.normal(m, 1, 64) for t in r3.TAUS} for o, m in (("K", 1.0), ("R", 0.4), ("3", 0.7))}
    G = {o: {t: rng.normal(0.1, 1, 64) for t in r3.TAUS} for o in ("K", "R", "3")}
    S = {a: {t: rng.poisson(2, 64) for t in r3.TAUS} for a in r3.UP_ARMS}
    CB3 = {t: rng.poisson(1, (64, len(rq.BKR_STATES))) for t in r3.TAUS}
    b = r3.beside(D, G, S, CB3, r3.TAUS)
    t = r3.TAUS[0]
    m = [float(np.mean(D[o][t])) for o in ("K", "R", "3")]
    assert b["D_M_across_orders"][t]["range"] == pytest.approx(max(m) - min(m))
    assert set(b["up_recipe_spread"][t]) == {"BKup-BKR", "BKup-BKup_3", "BKR-BKup_3"}


def _fake_arms(root, perm="f00", bk_lr=1e-3, perm_other=None):
    import json
    from trackC_writeup import c8pn2_train as t3
    for arm in ("BK_3",) + r3.ARMS3:
        d = root / arm
        d.mkdir(parents=True)
        p = perm_other if (perm_other and arm == "BKL_3") else perm
        (d / "meta.json").write_text(json.dumps({"init": ["A0", 256, "x"], "seed_order": t3.SEED_ORDER3,
                                                 "perm_sha256": p}))
        (d / "hook.json").write_text(json.dumps({"perm_sha256": p}))
        lines = []
        for s in range(257, t3.until(arm) + 1):
            lr = t3.rate(arm, s) * 1e-3 if arm != "BK_3" else bk_lr
            lines.append(json.dumps({"step": s, "lr": lr, "loss": 5.0}))
        (d / "train_log.jsonl").write_text("\n".join(lines) + "\n")


def test_twins3_closes_468_gaps(tmp_path, monkeypatch):
    from trackC_writeup import c8pn2 as c
    from trackC_writeup import c8pn2_train as t3
    monkeypatch.setattr(t3, "ROOT", tmp_path / "ok")
    _fake_arms(tmp_path / "ok")
    res = c.twins3()
    assert res["perm_sha256"] == "f00" and set(res["arms"]) == set(r3.ARMS3)
    monkeypatch.setattr(t3, "ROOT", tmp_path / "bklr")
    _fake_arms(tmp_path / "bklr", bk_lr=1.1e-3)
    with pytest.raises(c.C8pn2Refused, match="peak"):
        c.twins3()
    monkeypatch.setattr(t3, "ROOT", tmp_path / "perm")
    _fake_arms(tmp_path / "perm", perm_other="f01")
    with pytest.raises(c.C8pn2Refused, match="one order"):
        c.twins3()
    monkeypatch.setattr(t3, "ROOT", tmp_path / "bkr")
    _fake_arms(tmp_path / "bkr", perm=c.BKR_PERM)
    with pytest.raises(c.C8pn2Refused, match="BKR"):
        c.twins3()
