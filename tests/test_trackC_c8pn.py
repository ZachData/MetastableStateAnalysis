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


# C8′'s harness list (CodeRabbit on #426): the three holes, closed 2026-12-02 (Blocked 202 (a))

def test_first_bad_on_resume_matches_the_loop():
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c8pn_train as nt
    factor, run = ct.DIVERGE
    assert nt.first_bad([1.0] * 30, 256) is None
    losses = [1.0] * 200 + [factor * 10] * run       # the baseline long enough that the median stays low
    assert nt.first_bad(losses, 256) == 256 + 1 + 200


def test_producers_ok_legacy_and_new(monkeypatch):
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn as cn
    legacy = {"code": cn.LEGACY["code"]}
    monkeypatch.setattr(cm, "file_sha", lambda f: cn.LEGACY["deps"].get(f, "x"))
    assert cn.producers_ok(legacy)
    assert not cn.producers_ok({"code": "other"})
    monkeypatch.setattr(cm, "file_sha", lambda f: "changed")
    assert not cn.producers_ok(legacy)                       # a producer changed since (n1)
    new = {"code": cn.code_sha(), "deps": cn.deps()}
    assert cn.producers_ok(new)
    assert not cn.producers_ok({**new, "deps": {**new["deps"], "core/metrics.py": "older"}})


def test_cached_records_still_need_a_clean_finish(tmp_path, monkeypatch):
    from core import train_guard as tg
    from trackC_writeup import c8pn as cn
    monkeypatch.setitem(cn.CKPT, "BKM_R", tmp_path / "BKM_R")
    (tmp_path / "BKM_R").mkdir()
    with pytest.raises(tg.TrainRefused):
        cn.readable("BKM_R", 352)
    tg.mark_done(tmp_path / "BKM_R", 352)
    cn.readable("BKM_R", 352)
    cn.readable("BKM", 352)                                   # a reused arm has no done.json to check


def test_finish_if_done_checks_divergence_before_done(tmp_path):
    """The resume branch itself (/challenge-pr on #432, finding 4)."""
    from core import train_guard as tg
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c8pn_train as nt
    factor, run = ct.DIVERGE
    d = tmp_path / "arm"
    d.mkdir()
    assert nt.finish_if_done(d, "BKM_R", [1.0] * 10, 256, 300, 352) is False
    with pytest.raises(tg.TrainRefused):
        nt.finish_if_done(d, "BKM_R", [1.0] * 200 + [factor * 10] * run, 256, 352, 352)
    assert tg.refusal(d)["first_bad"] == 457
    ok = tmp_path / "ok"
    ok.mkdir()
    assert nt.finish_if_done(ok, "BKM_R", [1.0] * 96, 256, 352, 352) is True
    tg.check_readable(ok, 352)


def test_readers_call_readable_before_reading(tmp_path, monkeypatch):
    """per_item_S (c8pn) and counts (c8po) refuse a new arm without a clean finish before opening
    any record (/challenge-pr on #432, finding 4)."""
    from core import train_guard as tg
    from trackC_writeup import c8pn as cn
    from trackC_writeup import c8po as co
    monkeypatch.setitem(cn.CKPT, "BKL_R", tmp_path / "BKL_R")
    (tmp_path / "BKL_R").mkdir()
    with pytest.raises(tg.TrainRefused):
        cn.per_item_S(tmp_path / "nowhere", "BKL_R", ["k"], ["0.0001"], {})
    with pytest.raises(tg.TrainRefused):
        co.counts(tmp_path / "nowhere", "code", tmp_path / "BKL_R", "BKL_R", [], ["0.0001"])


def test_a_flat_plateau_in_a_96_update_arm_is_a_known_miss():
    """CodeRabbit on #439: the running-median detector cannot refuse a flat high tail once the tail
    is half the window, so a 96-update arm can never reach its run of 50. Pinned as a known limit
    (ROADMAP §8 C8′'s harness list); the three finished arms peak at ≤ 1.28× their first 16
    updates' median and end near their minimum (`status-C.md` "CodeRabbit across #427–#441")."""
    from trackC_writeup import c8pn_train as nt
    assert nt.first_bad([1.0] * 16 + [10.0] * 80, 256) is None


def test_records_needs_a_known_answer_under_todays_producers(tmp_path, monkeypatch):
    """ka.json carries deps(); records refuses one made under other producers (CodeRabbit on #433,
    #439, #441), and one from before ka recorded deps."""
    import json
    import types
    from trackC_writeup import c8pn as cn
    args = types.SimpleNamespace(out=str(tmp_path), arms=["BKM"], root=None)
    (tmp_path / "ka.json").write_text(json.dumps({"code": cn.code_sha()}))
    with pytest.raises(cn.C8pnRefused, match="producers"):
        cn.records(args)
    (tmp_path / "ka.json").write_text(json.dumps({"code": cn.code_sha(),
                                                  "deps": {**cn.deps(), "core/metrics.py": "older"}}))
    with pytest.raises(cn.C8pnRefused, match="producers"):
        cn.records(args)


def test_use_root_moves_only_the_new_arms(tmp_path, monkeypatch):
    from trackC_writeup import c8pn as cn
    monkeypatch.setattr(cn, "CKPT", dict(cn.CKPT))
    before = dict(cn.CKPT)
    cn.use_root(None)
    assert cn.CKPT == before
    cn.use_root(str(tmp_path))
    for a in rn.ARMS_NEW:
        assert cn.CKPT[a] == tmp_path.resolve() / a
    for a in ("BKM", "BKX", "BKL"):
        assert cn.CKPT[a] == before[a]


def test_raw_records_are_written_whole(tmp_path):
    import json
    from trackC_writeup import c8pn as cn
    f = tmp_path / "records" / "BKM" / "step320_k.json"
    cn._write_raw(f, {"e1c": [1.0, 2.0]})
    assert json.loads(f.read_text()) == {"e1c": [1.0, 2.0]}
    assert not list(f.parent.glob("*.tmp"))


def test_c8po_refuses_records_made_under_other_producers(tmp_path, monkeypatch):
    """CodeRabbit on #435: a dependency change that kept every six-state S could move the shared-step
    counts; producers() now refuses when READ_DEPS differ from the pinned producers'."""
    import hashlib
    import json
    from trackC_writeup import c8po as co
    monkeypatch.setattr(co, "DATA", tmp_path)
    now = co.read_deps()
    recs = {}
    for rel, made in ((rn.U1C, {**now}), (co.N1, {**now, "core/metrics.py": "older"})):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"deps": made}))
        recs[rel] = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
    monkeypatch.setattr(rn, "U1C_SHA", recs[rn.U1C])
    monkeypatch.setattr(co, "N1_SHA", recs[co.N1])
    with pytest.raises(co.C8poRefused, match=r"\(n1\)'s records were made under producers"):
        co.producers()


def test_an_interrupted_raw_write_leaves_no_record(tmp_path, monkeypatch):
    """A stop between the write and the rename leaves only a ``.tmp``, which the cache check never
    reads (/challenge-pr on #442, finding 3)."""
    import os
    from trackC_writeup import c8pn as cn
    f = tmp_path / "records" / "BKM" / "step320_k.json"

    def stop(*a):
        raise KeyboardInterrupt
    monkeypatch.setattr(os, "replace", stop)
    with pytest.raises(KeyboardInterrupt):
        cn._write_raw(f, {"e1c": [1.0]})
    assert not f.exists() and f.with_suffix(".tmp").exists()


def test_c8po_reads_the_new_arms_where_n1_found_them(tmp_path, monkeypatch):
    """producers() takes each (n1) arm's root from the pinned reading's `ckpt` (#442, finding 1)."""
    import hashlib
    import json
    from trackC_writeup import c8po as co
    monkeypatch.setattr(co, "DATA", tmp_path)
    now = co.read_deps()
    S = {k: [0] for k in rn.TAUS}
    u = {"deps": now, "S": {a: S for a in rn.ARMS_REUSED}, "inputs": {"library_hash": "h"}, "gated": list(rn.TAUS)}
    n = {"deps": now, "code": "c", "S": {a: S for a in rn.ARMS_RECORD},
         "ckpt": {a: str(tmp_path / "elsewhere" / a) for a in rn.ARMS_RECORD}}
    shas = {}
    for rel, body in ((rn.U1C, u), (co.N1, n)):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(body))
        shas[rel] = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
    (tmp_path / rn.U1C).parent.joinpath("inputs.json").write_text(json.dumps({"code": "u"}))
    monkeypatch.setattr(rn, "U1C_SHA", shas[rn.U1C])
    monkeypatch.setattr(co, "N1_SHA", shas[co.N1])
    arms = co.producers()["arms"]
    for a in rn.ARMS_NEW:
        assert arms[a][2] == tmp_path / "elsewhere" / a
