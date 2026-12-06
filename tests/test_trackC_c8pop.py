"""C8′ (o′) (`design-C8pop.md`): the offsets B_K holds, the excess over B_K, D's identity with the
matched-offset contrast, R_op and R_age, and the read on synthetic counts: a pure age effect and an
added count that grows after every overshoot (A-fade broken) both read "not shown", a timing effect
reads BOTH."""
import json

import numpy as np
import pytest

from trackC_writeup import c8pm_rules as rm
from trackC_writeup import c8po_rules as ro
from trackC_writeup import c8pop_rules as rp

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

A, B, NS, MX = ro.A, ro.B, ro.NS, ro.MIXED
EARLY = ("BKup", "BKD", "BKM", "BKX")


def test_offsets_are_held_by_every_arm_and_by_bk():
    assert rp.early_steps() == (288, 304, 320, 352)
    assert rp.late_steps() == (320, 336, 352, 384)
    for arm in EARLY:
        assert not rp.is_late(arm) and set(rp.early_steps()) <= set(ro.steps(arm))
    assert rp.is_late("BKL") and set(rp.late_steps()) <= set(ro.steps("BKL"))
    assert set(rp.early_steps()) | set(rp.late_steps()) <= set(rp.BK_STATES)
    assert 312 not in rp.BK_STATES and 368 not in rp.BK_STATES   # why offsets 24 and 80 are out


def _C(rng, timing, age, k=256, grow=None, bk_extra=0.0):
    """Counts: B_K ~ Poisson(0.3 + age(step)); each arm ~ Poisson(B_K's λ + timing(arm) + grow(arm) ×
    offset/72). ``grow`` > 0 breaks A-fade; ``age`` > 0 makes the count fall with the step."""
    grow = grow or {}

    def lam_bk(st):
        return 0.3 + bk_extra + age * np.clip((400 - np.asarray(st)) / 120, 0, None)
    C = {}
    for arm in EARLY + ("BKL",):
        st = np.array(ro.steps(arm))
        base = 288 if arm == "BKL" else 256
        lam = lam_bk(st) - bk_extra + timing.get(arm, 0.0) + grow.get(arm, 0.0) * (st - base - 24) / 72
        C[arm] = {t: rng.poisson(np.broadcast_to(lam, (k, 6))) for t in rp.TAUS}
    CB = {t: rng.poisson(np.broadcast_to(lam_bk(rp.BK_STATES), (k, len(rp.BK_STATES)))) for t in rp.TAUS}
    return C, CB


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


def test_excess_and_identity_by_hand():
    C = {a: {"t": np.arange(12).reshape(2, 6) + (100 if a == "BKL" else 0)} for a in EARLY + ("BKL",)}
    CB = {"t": np.tile(np.arange(7), (2, 1))}
    # BKM's states 280..352 → columns of 288, 304, 320, 352 = 1, 2, 3, 5; B_K's at those = 1, 2, 3, 5
    assert rp.excess(C, CB, "BKM", "t").tolist() == [[0, 0, 0, 0], [6, 6, 6, 6]]
    # BKL's states 312..384 → 320, 336, 352, 384 = 1, 2, 3, 5 (+100); B_K's = 3, 4, 5, 6
    assert rp.excess(C, CB, "BKL", "t")[0].tolist() == [98, 98, 98, 99]
    g = rp.g_age(CB, "t")
    assert g.tolist() == [(3 + 4 + 5 + 6) - (1 + 2 + 3 + 5)] * 2
    assert np.array_equal(rp.raw_pair(C, "BKM", "BKL", "t"), rp.d_pair(C, CB, "BKM", "BKL", "t") - g)
    with pytest.raises(rp.C8popRuleRefused, match="shape"):
        rp.excess(C, {"t": np.zeros((2, 6))}, "BKM", "t")


@pytest.mark.parametrize("ok, cells, want", [
    (False, dict(M_e=A, X_e=A), rp.CHECK_FAILED),
    (True, dict(M_e=A, X_e=B), rp.LATE),
    (True, dict(M_e=A, X_e=A), rp.BOTH),
    (True, dict(M_e=A, X_e=NS), rp.ONE),
    (True, dict(M_e=MX, X_e=A), rp.ONE),
    (True, dict(M_e=NS, X_e=MX), rp.NOT_SHOWN),
])
def test_r_op_table(ok, cells, want):
    assert rp.r_op(ok, cells) == want


def test_r_age_map():
    assert rp.r_age(A) == rp.AGE_RISES and rp.r_age(B) == rp.AGE_FALLS
    assert rp.r_age(NS) == rp.AGE_FLAT and rp.r_age(MX) == rp.AGE_MIXED


TIMING = {"BKup": 1.5, "BKD": 1.5}


def test_timing_effect_reads_both(cheap):
    C, CB = _C(np.random.default_rng(0), {**TIMING, "BKM": .5, "BKX": .5}, 0.0)
    res = rp.read(C, CB, rp.TAUS)
    assert res["pass"], res["checks"]
    assert res["R_op"] == rp.BOTH and res["R_age"] == rp.AGE_FLAT


def test_pure_age_effect_is_differenced_out(cheap):
    """The count falls with the step in every arm alike: the raw matched-offset contrast reads early
    above, D does not, and G names the age term."""
    C, CB = _C(np.random.default_rng(1), TIMING, 1.5)
    res = rp.read(C, CB, rp.TAUS)
    assert res["pass"], res["checks"]
    assert res["R_op"] == rp.NOT_SHOWN and res["R_age"] == rp.AGE_FALLS
    assert all(v["cell"] == A for v in res["beside"]["raw_matched"]["M_e"]["per_tau"].values())


def test_a_fade_broken_alike_in_every_arm_is_not_timing(cheap):
    """(o)'s failure mode (`/challenge-pr` on #428, finding 3): an added count that grows after the
    overshoot. Equal growth in early and late arms reads "not shown" here, as it should."""
    grow = {a: 1.0 for a in EARLY + ("BKL",)}
    C, CB = _C(np.random.default_rng(6), TIMING, 0.0, grow=grow)
    res = rp.read(C, CB, rp.TAUS)
    assert res["pass"], res["checks"]
    assert res["R_op"] == rp.NOT_SHOWN


def test_late_above_and_failed_control(cheap):
    C, CB = _C(np.random.default_rng(2), {**TIMING, "BKL": .8}, 0.0)
    assert rp.read(C, CB, rp.TAUS)["R_op"] == rp.LATE
    C, CB = _C(np.random.default_rng(3), {"BKM": .5, "BKX": .5}, 0.0)
    res = rp.read(C, CB, rp.TAUS)
    assert not res["checks"]["positive"] and res["R_op"] == rp.CHECK_FAILED


def test_planted_null_separates_rarely(cheap):
    C, CB = _C(np.random.default_rng(4), TIMING, 0.0)
    assert rp.read(C, CB, rp.TAUS)["planted_null"]["pass"]


def test_read_refuses_missing_arm_and_wrong_tau(cheap):
    C, CB = _C(np.random.default_rng(5), TIMING, 0.0)
    with pytest.raises(rp.C8popRuleRefused, match="missing"):
        rp.read({a: v for a, v in C.items() if a != "BKD"}, CB, rp.TAUS)
    with pytest.raises(rp.C8popRuleRefused, match="τ"):
        rp.read(C, CB, rp.TAUS[:2])


def _bk_dir(tmp_path, rate="peak flat", lr=1e-3, until=384, gone=()):
    from trackC_writeup import c8pop as cp
    d = tmp_path / "BK"
    (d / "ckpt").mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"rate": rate, "init": ["A0", 256, "saved weights"]}))
    lines = [{"segment": {"from": 256}}] + [{"step": s, "lr": lr, "loss": 5.0} for s in range(257, until + 1)]
    (d / "train_log.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    for s in rp.BK_STATES:
        if s not in gone:
            (d / "ckpt" / f"step{s}").mkdir()
    return cp, d


def test_bk_ok_refuses_a_wrong_twin(tmp_path):
    cp, d = _bk_dir(tmp_path)
    assert cp.bk_ok(d)["rate"] == "peak flat"
    for kw, msg in ((dict(rate="peak; 1.5 x peak for 289-304"), "rate"), (dict(lr=2e-4), "lr"),
                    (dict(until=352), "stops"), (dict(gone=(336,)), "no checkpoint")):
        cp, d = _bk_dir(tmp_path / msg.replace(" ", "_"), **kw)
        with pytest.raises(cp.C8popRefused, match=msg):
            cp.bk_ok(d)


def _twin_dirs(tmp_path, init=("A0", 256), loss257=5.0, lr_out=1e-3, win=(1.5e-3,) * 16):
    """B_K and a late arm (window 289–304) on the same 257 loss unless told otherwise."""
    def write(d, rate_of, l257, ini):
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"init": list(ini)}))
        rows = [{"step": s, "lr": rate_of(s), "loss": l257 if s == 257 else 5.0 - s / 1e4} for s in range(257, 385)]
        (d / "train_log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    bk, arm = tmp_path / "BK", tmp_path / "BKL"
    write(bk, lambda s: 1e-3, 5.0, ("A0", 256))
    write(arm, lambda s: win[s - 289] if 289 <= s <= 304 else lr_out, loss257, init)
    return bk, arm


def test_twin_ok_and_its_refusals(tmp_path):
    from trackC_writeup import c8pop_twin as tw
    bk, arm = _twin_dirs(tmp_path / "ok")
    r = tw.twin_ok("BKL", arm, bk)
    assert r["loss257_diff"] == 0 and r["window"] == [289, 304] and r["max_pre_window_loss_diff"] == 0
    for kw, msg in ((dict(init=("A0", 128)), "init"), (dict(loss257=5.01), "257"),
                    (dict(lr_out=2e-4), "lr"), (dict(win=(1.5e-3,) * 15 + (1.4e-3,)), "lr")):
        bk, arm = _twin_dirs(tmp_path / msg / str(len(kw)) / str(abs(hash(str(kw)))), **kw)
        with pytest.raises(tw.TwinRefused, match=msg):
            tw.twin_ok("BKL", arm, bk)
