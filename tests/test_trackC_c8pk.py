"""C8′ (k)'s rules (`trackC_writeup/c8pk_rules.py`): pure, synthetic inputs only (no records read)."""
import numpy as np
import pytest

from trackC_writeup import c8pk_rules as r

pytestmark = pytest.mark.deps  # the rules import trackA_force.a1a for REPO

TAUS = ("9.61e-05", "0.0001", "0.0003")


def test_shared_states_match_by_offset():
    assert r.states("BKM") == (280, 288, 304, 320, 336, 352)
    assert r.states("BKL") == (312, 320, 336, 352, 368, 384)
    assert r.ALL_OFFSETS == (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96)
    with pytest.raises(r.C8pkRuleRefused):
        r.states("F")


def test_outside_count_drops_t1_t2():
    vio = np.array([[1, 1, 1, 0, 1], [0, 0, 0, 0, 0]])
    assert r.outside_count(vio).tolist() == [2, 0]


def test_sign_flip_floor_and_exact_p():
    sf = r.sign_flip([1, 2, 3, 4, 5, 6, 7])
    assert sf["p"] == pytest.approx(2 / 128) and sf["p_min"] == pytest.approx(2 / 128)
    sf = r.sign_flip([1, 1, 1, 1, 1, 0, 0])          # zeros add nothing: 5 nonzero → 2/32
    assert sf["n_nonzero"] == 5 and sf["p"] == pytest.approx(2 / 32) == sf["p_min"]
    z = r.sign_flip([0] * 7)                          # n = 0: every pattern ties (#403, CodeRabbit)
    assert z["p"] == z["p_min"] == 1.0 and r.cell(z) == r.NOT_SEP[1]
    # one opposite sign at the smallest |d|: patterns at least as extreme are ±(all +), ±(only the 1 flipped)
    assert r.sign_flip([-1, 2, 3, 4, 5, 6, 7])["p"] == pytest.approx(4 / 128)


def test_cells():
    assert r.cell(r.sign_flip([1] * 7)) == "A higher"
    assert r.cell(r.sign_flip([-1] * 7)) == "B higher"
    assert r.cell(r.sign_flip([1, -1, 1, -1, 1, -1, 1])) == "not separated, resolvable"
    assert r.cell(r.sign_flip([1, 1, 1, 1, 1, 0, 0])) == "not separated, unresolvable"


def test_over_tau():
    assert r.over_tau({"a": "A higher", "b": "A higher"}) == "A higher"
    assert r.over_tau({"a": r.NOT_SEP[0], "b": r.NOT_SEP[1]}) == r.NOT_SEP[1]
    assert r.over_tau({"a": "A higher", "b": r.NOT_SEP[0]}) == "mixed"
    with pytest.raises(r.C8pkRuleRefused):
        r.over_tau({})


def _S(**arms):
    return {a: {k: list(v) for k in TAUS} for a, v in arms.items()}


BASE = dict(BKup=[5] * 7, BKD=[5] * 7, BKL=[1] * 7, BK=[1] * 7)


def test_read_planted_null_passes_on_identical_replicate():
    out = r.read(_S(**BASE, BKM=[4] * 7, BKX=[4] * 7), TAUS)
    assert out["controls"]["planted_null"]["pass"] and out["controls"]["positive"]["pass"]
    assert out["controls"]["planted_null"]["kind"] == "identical: plumbing only"     # #403, finding 2
    assert out["R_k"] == "early above late at BKL's size, on both scales" and out["R_l"] == "(l) dropped"


def test_read_absolute_only_and_not_separated():
    out = r.read(_S(**BASE, BKM=[4] * 7, BKX=[2, 0, 1, 0, 2, 0, 1]), TAUS)   # d: 5 nonzero
    assert out["pairs"]["BKX-BKL"]["label"] == "not separated, unresolvable"
    assert out["pairs"]["BKM-BKX"]["label"] == "A higher"                         # d 2,4,3,4,2,4,3
    assert out["R_k"] == "early above late at BKL's absolute size only"
    out = r.read(_S(**BASE, BKM=[4] * 7, BKX=[1] * 7), TAUS)
    assert out["pairs"]["BKM-BKX"]["label"] == "A higher"
    assert out["R_k"] == "early above late at BKL's absolute size only" and out["R_l"] == "(l) dropped"
    # #403, finding 1: BKM above late, BKX not, but BKM and BKX not told apart → no "absolute only"
    out = r.read(_S(**BASE, BKM=[2] * 7, BKX=[2, 1, 2, 1, 2, 1, 1]), TAUS)
    assert out["pairs"]["BKX-BKL"]["label"] in r.NOT_SEP and out["pairs"]["BKM-BKX"]["label"] != "A higher"
    assert out["R_k"] == "BKM above late; BKX separated from neither"
    out = r.read(_S(**BASE, BKM=[1, 1, 1, 1, 1, 2, 2], BKX=[1] * 7), TAUS)
    assert out["R_k"] == "not separated at BKL's size, on 7 prompts"
    assert out["R_l"].startswith("(l) eligible: not separated (ties)")
    out = r.read(_S(**BASE, BKM=[2, 0, 2, 0, 2, 0, 2], BKX=[0, 2, 0, 2, 0, 2, 2]), TAUS)
    assert out["R_k"] == "not separated at BKL's size, on 7 prompts"
    assert out["R_l"].startswith("(l) eligible: not separated (dissenting prompts)")


def test_failed_control_makes_it_descriptive():
    out = r.read(_S(**{**BASE, "BKD": [1] * 7}, BKM=[4] * 7, BKX=[4] * 7), TAUS)
    assert not out["controls"]["planted_null"]["pass"]
    assert out["controls"]["planted_null"]["kind"] == "replicate differs"
    assert out["R_k"].startswith("descriptive") and out["R_l"] == "(l) dropped"
    out = r.read(_S(**{**BASE, "BKup": [1, 1, 1, 1, 1, 2, 2], "BKD": [1, 1, 1, 1, 1, 2, 2]},
                    BKM=[4] * 7, BKX=[4] * 7), TAUS)
    assert not out["controls"]["positive"]["pass"] and out["R_k"].startswith("descriptive")


def test_reversed_and_mixed():
    out = r.read(_S(**{**BASE, "BKL": [3] * 7}, BKM=[1] * 7, BKX=[3] * 7), TAUS)
    assert out["R_k"] == "late above early in at least one arm"
    S = _S(**BASE, BKM=[4] * 7, BKX=[4] * 7)
    S["BKX"]["0.0003"] = [1] * 7                     # one τ differs → that pair "mixed"
    assert r.read(S, TAUS)["R_k"] == "mixed: no label"
