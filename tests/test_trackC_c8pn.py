"""C8′ (n1) (`design-C8pn.md`): the label R_n, the read on synthetic S, the arms' recipes and saves."""
import numpy as np
import pytest

from trackC_writeup import c8pm_rules as rm
from trackC_writeup import c8pn_rules as rn

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

AB, AW, BB, NW, NU = rm.A_BEYOND, rm.A_WITHIN, rm.B_BEYOND, rm.NS_WITHIN, rm.NS_UNDEC


@pytest.mark.parametrize("ok, cells, want", [
    (False, dict(M=AB, X=AB, M_R=AB, X_R=AB), rn.CHECK_FAILED),
    (True, dict(M=AW, X=NW, M_R=AB, X_R=AB), rn.VAL_NOT),
    (True, dict(M=AW, X=AW, M_R=BB, X_R=AW), rn.SIGN_ORDER),
    (True, dict(M=AW, X=AW, M_R=AW, X_R=AB), rn.BOTH),
    (True, dict(M=AB, X=AB, M_R=AB, X_R=AB), rn.BOTH_BEYOND),
    (True, dict(M=AW, X=AW, M_R=AW, X_R=NU), rn.ONE_SCALE.format("absolute")),
    (True, dict(M=AW, X=AW, M_R=NW, X_R=AW), rn.ONE_SCALE.format("ratio")),
    (True, dict(M=AW, X=AW, M_R=NW, X_R=NU), rn.ONLY_KUP),
    (True, dict(M=AW, X=AW, M_R="mixed", X_R="mixed"), rn.ONLY_KUP),
])
def test_r_n_table(ok, cells, want):
    assert rn.r_n(ok, cells) == want


def _S(rng, shift):
    """Synthetic S per arm: a shared item effect, the controls apart, early arms shifted per order."""
    base = rng.poisson(6, rn.K).astype(float)
    out = {}
    for arm in rn.ARMS:
        v = base + rng.normal(0, 0.7, rn.K)
        v += {"BKup": 4.0, "BKD": 4.0, "BKR": 3.6, "BKM": shift[0], "BKX": shift[0],
              "BKM_R": shift[1], "BKX_R": shift[1]}.get(arm, 0.0)
        out[arm] = {k: np.round(np.clip(v, 0, None)).astype(int).tolist() for k in rn.TAUS}
    return out


@pytest.mark.parametrize("shift, want", [((1.0, 1.0), rn.BOTH_BEYOND), ((0.3, 0.3), rn.BOTH), ((1.0, 0.0), rn.ONLY_KUP),
                                         ((1.0, -1.0), rn.SIGN_ORDER), ((0.0, 1.0), rn.VAL_NOT)])
def test_read_names_the_planted_order_effect(shift, want, monkeypatch):
    for k, v in (("N_PLANT", 100), ("N_FLIP_PLANT", 999), ("N_BOOT_PLANT", 200)):
        monkeypatch.setattr(rm, k, v)                 # the planted null, cheaper for speed
    res = rn.read(_S(np.random.default_rng(0), shift), rn.TAUS)
    assert res["pass"], res["checks"]
    assert res["R_n"] == want
    assert set(res["beside"]) == {"M", "X"}


def test_read_refuses_a_missing_arm_or_other_taus():
    S = _S(np.random.default_rng(1), (1, 1))
    with pytest.raises(rn.C8pnRuleRefused, match="missing"):
        rn.read({a: v for a, v in S.items() if a != "BKL_R"}, rn.TAUS)
    with pytest.raises(rn.C8pnRuleRefused, match="τ"):
        rn.read(S, rn.TAUS[:2])


def test_states_are_the_twins():
    from trackC_writeup import c8pk_rules as pk
    for arm, twin in rn.TWIN.items():
        assert rn.states(arm) == pk.states(twin)
    assert rn.states("BKR") == pk.states("BKup")


def test_recipes_saves_and_ends():
    from trackC_writeup import c8p_rules as r8p
    from trackC_writeup import c8ph_rules as rh
    from trackC_writeup import c8pn_train as nt
    for s in range(257, 385):
        assert nt.rate("BKL_R", s) == r8p.late_rate_factor(s)
        if s <= 352:
            assert nt.rate("BKM_R", s) == rh.rate_factor(s, 1.4227)
            assert nt.rate("BKX_R", s) == rh.rate_factor(s, 1.3962)
    assert nt.until("BKM_R") == nt.until("BKX_R") == 352 and nt.until("BKL_R") == 384
    assert nt.saves("BKM_R") == (272, 280, 288, 304, 320, 336, 352)
    assert nt.saves("BKL_R") == (288, 304, 312, 320, 336, 352, 368, 384)
    with pytest.raises(nt.C8pnTrainRefused):
        nt.rate("BKup", 260)


def test_bkl_r_recipe_is_read_from_the_twin(tmp_path, monkeypatch):
    """#426 finding 4: BKL_R's check reads BKL's meta.json `rate`, not a constant against itself."""
    import json
    from trackC_writeup import c8pn_train as nt
    d = tmp_path / "BKL"
    d.mkdir()
    monkeypatch.setattr(nt, "HDD", tmp_path)
    monkeypatch.setattr(nt, "TWIN_DIR", {**nt.TWIN_DIR, "BKL": "BKL"})
    (d / "meta.json").write_text(json.dumps({"rate": "peak; 1.5054 x peak for 289-304"}))
    assert nt.check_recipe("BKL_R")["window"] == [289, 304]
    (d / "meta.json").write_text(json.dumps({"rate": "peak; 1.4 x peak for 289-304"}))
    with pytest.raises(nt.C8pnTrainRefused, match="rate"):
        nt.check_recipe("BKL_R")
