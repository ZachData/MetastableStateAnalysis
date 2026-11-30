"""C8′ (j)'s rules (`trackC_writeup/c8pj_rules.py`): pure, no torch; one known answer on (h)'s records."""
from pathlib import Path

import numpy as np
import pytest

from trackC_writeup import c8ph_rules as rh
from trackC_writeup import c8pj_rules as r

pytestmark = pytest.mark.deps  # the rules import trackA_force.a1a for REPO


def test_targets_on_both_scales():
    assert r.EXTRA_L_ABS == pytest.approx(10.531976333709821, rel=1e-12)
    assert r.TARGET_ADD == pytest.approx(0.15888206256996104, rel=1e-12)
    assert r.TARGET_RATIO == pytest.approx(0.15808080055829934, rel=1e-12)
    assert r.TARGET_X == r.TARGET_RATIO            # the smaller (#400, finding 3)
    # on BKL's own relative scale its extra was 0.041413 (u1f hcheck "gap")
    assert r.EXTRA_L_ABS / rh.NORM_L_288 == pytest.approx(0.041413016096796026, rel=2e-5)
    assert r.STEP_K_EARLY == pytest.approx(rh.INC_K * rh.NORM_A0_256, rel=1e-12)


def test_band_is_no_larger_than_bkl_on_the_additive_and_absolute_scales():
    hi, lo = r.TARGET_X + r.TOL_X, r.TARGET_X - r.TOL_X
    assert hi < r.TARGET_ADD < r.INC_M < rh.TARGET
    assert lo > rh.INC_K
    assert r.TOL_X == pytest.approx(0.25 * (r.TARGET_ADD - r.TARGET_RATIO))
    b = r.h_size(hi)["beside"]
    assert b["over_BKL_additive_scale"] < 1 and b["over_BKL_absolute"] < 1
    assert abs(b["over_BKL_ratio_scale"] - 1) < 0.0013


def test_first_guess_brackets_with_bk_and_bkm():
    c = r.first_guess()
    assert c == pytest.approx(1 + (r.TARGET_X - rh.INC_K) * (r.C_M - 1) / (r.INC_M - rh.INC_K), abs=1e-12)
    assert 1.39 < c < 1.40


def test_next_c_uses_the_other_side():
    lo = (1.40, r.TARGET_X - 0.001)
    c = r.next_c([lo])
    assert lo[0] < c < r.C_M            # against BKM's (1.4227, above the target)
    hi = (1.41, r.TARGET_X + 0.001)
    assert 1.0 < r.next_c([hi]) < 1.41
    assert r.next_c([lo, hi]) == pytest.approx(1.40 + 0.01 * 0.5)


def test_grids():
    assert r.T_STATES == (256, 257, 258, 260, 264, 268, 272, 280, 288, 304, 320, 336, 352, 384)
    added = sorted(set(r.F_STATES) - set(r.T_STATES))
    assert added == [289, 290, 292, 296, 300, 312, 368]
    assert r.saves("BKX") == r.F_STATES and 272 in r.F_STATES
    with pytest.raises(r.C8pjRuleRefused):
        r.saves("BKM")


def test_grid_is_bkls():
    from trackC_writeup import c8p_fine
    assert list(r.F_STATES) == c8p_fine.fine_states()


def test_labels():
    ev, no, so = {"a": True, "b": True}, {"a": False, "b": False}, {"a": True, "b": False}
    on = {"a": 280, "b": 280}
    assert r.r_scale(ev, on, True) == "timing at the matched size"
    assert r.r_scale(no, {"a": None, "b": None}, True).startswith("none")
    assert r.r_scale(so, on, True).startswith("mixed")
    assert r.r_scale(ev, on, False).startswith("refused")
    assert r.r_scale(ev, {"a": 256, "b": 280}, True).startswith("refused")
    with pytest.raises(r.C8pjRuleRefused):
        r.r_scale({}, {}, True)
    n = {"a": 280, "b": 280}
    assert r.r_grid({"a": "same", "b": "same"}, n) == "the same run on the finer grid"
    assert r.r_grid({"a": "same", "b": "shortened"}, n).startswith("the same onset")
    assert r.r_grid({"a": "split", "b": "split"}, n) == "split on the finer grid"
    assert r.r_grid({"a": "F only", "b": "F only"}, n) == "on the finer grid only"
    assert r.r_grid({"a": "neither", "b": "neither"}, {"a": None, "b": None}) == "none on either grid"
    assert r.r_grid({"a": "same", "b": "split"}, n) == "mixed"
    t = "timing at the matched size"
    assert r.r_j(t, "the same run on the finer grid").startswith("timing holds: at")
    assert r.r_j(t, "the same onset on the finer grid, a gap inside the run").startswith("timing holds at")
    assert r.r_j(t, "split on the finer grid").startswith("timing on B_K↑'s grid only")
    assert r.r_j(t, "mixed") == "mixed: no label"
    nn = "none at the matched size"
    assert r.r_j(nn, "on the finer grid only").startswith("timing on the finer grid only")
    assert r.r_j(nn, "none on either grid").startswith("not timing")
    assert r.r_j(nn, "mixed") == "mixed: no label"
    assert r.r_j("refused: H-size_X failed", "none on either grid") == "refused"


def _mat(states, top):
    """Rows of per-transition counts; transition 3 (outside {T1, T2}) carries ``top``; T1 always 7."""
    m = np.zeros((len(states), 6), dtype=int)
    for i, s in enumerate(states):
        m[i][1] = 7
        m[i][3] = top.get(s, 0)
    return m


def test_margin_on_a_planted_run():
    st = list(r.T_STATES)
    top = {280: 5, 288: 5, 304: 4}            # (h)'s BKM shape: (280, 304], 4 of 7 at 304
    b = r.run_counts(_mat(st, top), st)
    assert b["top"][304] == 4 and b["margin"] == 1
    # the finer grid with a gap at 296: the run splits and is too short
    fs = list(r.F_STATES)
    top_f = {280: 5, 288: 5, 289: 5, 290: 5, 292: 5, 300: 4, 304: 4}
    from trackC_writeup import c4pdf_rules as rl
    assert not rl.transient(_mat(fs, top_f), fs)["present"]
    assert r.run_counts(_mat(fs, top_f), fs)["margin"] is None
    top_f[296] = 4
    assert rl.transient(_mat(fs, top_f), fs)["present"]


H_OUT = Path("/run/media/system/WDS_500/Mets/data/trackC/c8p/2026-11-30-h")


@pytest.mark.skipif(not (H_OUT / "records_root").exists(), reason="(h)'s records are not on this machine")
def test_known_answer_hs_bkm_margin_is_one_prompt():
    from trackC_writeup import c4pdf_read as pr
    from trackC_writeup import c4pdf_rules as rl
    st = list(r.T_STATES)
    arms = pr.gated_arms()
    mats = pr.mats_of(pr.load_recs(H_OUT / "records_root", "BKM", st), st, arms)
    got = {k: r.run_counts(mats[k], st) for k in arms}
    assert all(rl.transient(mats[k], st)["onset"] == 280 for k in arms)
    assert min(g["margin"] for g in got.values()) == 1
    assert all(g["top"][304] == 4 for g in got.values())


def _read(top_t, top_f):
    from trackC_writeup import c4pdf_rules as rl
    t = rl.transient(_mat(list(r.T_STATES), top_t), list(r.T_STATES))
    f = rl.transient(_mat(list(r.F_STATES), top_f), list(r.F_STATES))
    return t, f, r.compare(t, f)


def test_case_a_the_coarse_grid_misses_a_run():
    """#400 finding 1, case A: 304 drops to 3 of 7, 289-300 hold 4: none on T, a run from 280 on F."""
    top = {280: 5, 288: 5, 304: 3}
    top_f = {**top, **{s: 4 for s in (289, 290, 292, 296, 300)}}
    t, f, c = _read(top, top_f)
    assert not t["present"] and f["present"] and f["onset"] == 280 and c == "F only"
    scale = r.r_scale({"a": False}, {"a": None}, True)
    grid = r.r_grid({"a": c}, {"a": f["onset"]})
    assert r.r_j(scale, grid).startswith("timing on the finer grid only")


def test_case_b_a_later_run_is_not_the_same_run():
    """#400 finding 1, case B: the 280 run breaks at 289 and a later run (290-312) qualifies on F."""
    top = {280: 5, 288: 5, 304: 4}
    top_f = {**top, **{289: 3, 290: 4, 292: 4, 296: 4, 300: 4, 312: 4}}
    t, f, c = _read(top, top_f)
    assert t["present"] and t["onset"] == 280 and f["present"] and f["onset"] == 290 and c == "split"
    grid = r.r_grid({"a": c}, {"a": f["onset"]})
    assert r.r_j("timing at the matched size", grid).startswith("timing on B_K↑'s grid only")


def test_compare_same_and_shortened():
    top = {280: 5, 288: 5, 304: 4}
    full = {**top, **{s: 4 for s in (289, 290, 292, 296, 300)}}
    assert _read(top, full)[2] == "same"
    gap = {**full, **{300: 3}}          # 280..296 spans 16: same onset, earlier end
    assert _read(top, gap)[2] == "shortened"
