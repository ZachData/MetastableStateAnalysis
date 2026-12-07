"""C8′ (p″)'s rule (`design-C8pppp.md`, `c8pppp_rules.py`): presence needs the run-noise bar, R_pp
follows its table in order (refused arms included), R_match reads early minus late at 1.58, and a
failed check words nothing."""
import numpy as np
import pytest

from trackC_writeup import c8pppp_rules as r

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

TAUS = r.TAUS
ARMS = ("BKL_3", "BKd158_3", "BKLd158_3", "BKLd170_3")


def _E(levels, n=64, seed=0, noise=0.1, drop=()):
    """Excess arrays per arm: each item's four offsets sum to about the arm's level."""
    g = np.random.default_rng(seed)
    out = {}
    for a, lv in zip(ARMS, levels):
        if a in drop:
            continue
        base = np.full((n, 4), lv / 4.0) + g.normal(0, noise, (n, 4))
        out[a] = {k: base * (1.0 if k != "0.0003" else 0.7) for k in TAUS}
    return out


NONE_REFUSED = {"BKLd158_3": False, "BKLd170_3": False}


def test_s_sums_offsets():
    E = _E([0.1, 5.0, 0.3, 0.6], noise=0.0)
    assert np.allclose(r.s_of(E, "BKLd170_3", "9.61e-05"), 0.6)


@pytest.mark.parametrize("l158,l170,want", [
    (0.8, 1.5, r.P158),
    (0.8, 0.0, r.P158),
    (0.0, 0.8, r.SWITCH),
    (-0.8, 0.8, r.SWITCH),
    (0.0, 0.0, r.FLAT),
    (0.12, 0.15, r.FLAT),
    (-0.8, 0.0, r.BELOW_TWIN),
    (0.0, -0.8, r.BELOW_TWIN),
])
def test_r_pp_table(l158, l170, want):
    res = r.read(_E([0.0, 5.0, l158, l170]), NONE_REFUSED, True, True, True, TAUS)
    assert res["pass"] and res["R_pp"] == want


def test_bar_holds_a_separated_small_excess_absent():
    res = r.read(_E([0.0, 5.0, 0.15, 0.15], noise=0.02), NONE_REFUSED, True, True, True, TAUS)
    assert res["presence"]["BKLd158_3"]["cell"] == r.A
    assert res["presence"]["BKLd158_3"]["class"] == r.ABSENT and res["R_pp"] == r.FLAT


def test_refused_arms():
    E = _E([0.0, 5.0, 0.0, 0.0], drop=("BKLd170_3",))
    res = r.read(E, {"BKLd158_3": False, "BKLd170_3": True}, True, True, True, TAUS)
    assert res["R_pp"] == r.FLAT_DIV and res["presence"]["BKLd170_3"]["class"] == r.REFUSED
    E = _E([0.0, 5.0, 0.0, 0.8], drop=("BKLd158_3",))
    res = r.read(E, {"BKLd158_3": True, "BKLd170_3": False}, True, True, True, TAUS)
    assert res["R_pp"] == r.REF158 and res["R_match"] == r.REF158 and res["match"] is None
    E = _E([0.0, 5.0, 0.0, 0.0])
    with pytest.raises(r.C8ppppRuleRefused):
        r.read(E, {"BKLd158_3": False, "BKLd170_3": True}, True, True, True, TAUS)


def test_match():
    res = r.read(_E([0.0, 5.0, 0.3, 0.6]), NONE_REFUSED, True, True, True, TAUS)
    assert res["R_match"] == r.M_A
    res = r.read(_E([0.0, 0.3, 0.3, 0.6], noise=0.0), NONE_REFUSED, True, True, True, TAUS)
    assert res["R_match"] == r.M_NS


@pytest.mark.parametrize("flags", [(False, True, True), (True, False, True), (True, True, False)])
def test_failed_check_words_nothing(flags):
    res = r.read(_E([0.0, 5.0, 0.8, 1.5]), NONE_REFUSED, *flags, TAUS)
    assert not res["pass"] and res["R_pp"] == res["R_match"] == r.CHECK_FAILED


def test_known_answers_are_a_check():
    res = r.read(_E([0.8, 5.0, 0.8, 1.5]), NONE_REFUSED, True, True, True, TAUS)     # BKL_3 present
    assert res["checks"]["checks"]["known_answers"] is False and res["R_pp"] == r.CHECK_FAILED
    res = r.read(_E([0.0, 0.0, 0.8, 1.5]), NONE_REFUSED, True, True, True, TAUS)     # early absent
    assert res["checks"]["checks"]["known_answers"] is False


def test_refuses_bad_input():
    E = _E([0.0, 5.0, 0.3, 0.6])
    with pytest.raises(r.C8ppppRuleRefused):
        r.read({a: v for a, v in E.items() if a != "BKL_3"}, NONE_REFUSED, True, True, True, TAUS)
    with pytest.raises(r.C8ppppRuleRefused):
        r.read(E, NONE_REFUSED, True, True, True, TAUS[:2])
    with pytest.raises(r.C8ppppRuleRefused):
        r.read(E, {"BKLd158_3": False}, True, True, True, TAUS)
    E["BKLd158_3"] = {k: v[:, :3] for k, v in E["BKLd158_3"].items()}
    with pytest.raises(r.C8ppppRuleRefused):
        r.read(E, NONE_REFUSED, True, True, True, TAUS)


def test_ladder_matches_trainer():
    from trackC_writeup import c8pppp_train as tq
    f = dict(r.LADDER)
    assert all(f[a] == tq.FACTOR[a] for a in tq.ARMS) and set(r.NEW) == set(tq.ARMS)
    assert [c for _, c in r.LADDER] == sorted(c for _, c in r.LADDER)
    from trackC_writeup import c8pp_train as tp
    assert tp.FACTOR[r.EARLY_MATCH] == tq.FACTOR["BKLd158_3"]


def test_twins_reaches_a_refusal_at_the_first_update(tmp_path, monkeypatch):
    """CodeRabbit on #470: a run refused at 257 logs no update; twins must still describe it."""
    import json as _json
    from core import train_guard as tg
    from trackC_writeup import c8pppp as q
    from trackC_writeup import c8pppp_train as tq
    roots = {}
    for arm in ("BK_3",) + tq.ARMS:
        d = tmp_path / arm
        d.mkdir()
        meta = {"init": ["A0", 256, "x"], "seed_order": tq.SEED_ORDER3, "perm_sha256": "abc"}
        (d / "meta.json").write_text(_json.dumps(meta))
        (d / "hook.json").write_text(_json.dumps({"perm_sha256": "abc"}))
        roots[arm] = d
    peak = 1e-3
    rows = [{"segment": {}}]
    (roots["BK_3"] / "train_log.jsonl").write_text(
        "\n".join(_json.dumps(r) for r in rows + [{"step": s, "lr": peak, "loss": 5.0} for s in range(257, 385)]))
    ok = tq.ARMS[0]
    (roots[ok] / "train_log.jsonl").write_text("\n".join(_json.dumps(r) for r in rows + [
        {"step": s, "lr": tq.rate(ok, s) * peak, "loss": 5.0} for s in range(257, 385)]))
    bad = tq.ARMS[1]
    (roots[bad] / "train_log.jsonl").write_text(_json.dumps(rows[0]))
    tg.mark_refused(roots[bad], first_bad=257, reason="non-finite loss")
    monkeypatch.setattr(q, "arm_root", lambda arm: roots[arm])
    out = q.twins(tq.ARMS)
    assert out[bad]["refused"] and out[bad]["loss257_diff"] is None and out[bad]["last_logged"] == 256
    assert not out[ok]["refused"] and out[ok]["loss257_diff"] == 0.0
