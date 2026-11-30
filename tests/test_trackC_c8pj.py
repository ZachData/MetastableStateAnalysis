"""C8′ (j)'s rules (`trackC_writeup/c8pj_rules.py`): pure, no torch; one known answer on (h)'s records."""
from pathlib import Path

import numpy as np
import pytest

from trackC_writeup import c8ph_rules as rh
from trackC_writeup import c8pj_rules as r

pytestmark = pytest.mark.deps  # the rules import trackA_force.a1a for REPO


def test_target_is_bk_early_step_plus_bkls_extra():
    assert r.EXTRA_L_ABS == pytest.approx(10.531976333709821, rel=1e-12)
    assert r.TARGET_X == pytest.approx(0.15888206256996104, rel=1e-12)
    # on BKL's own relative scale its extra was 0.041413 (u1f hcheck "gap")
    assert r.EXTRA_L_ABS / rh.NORM_L_288 == pytest.approx(0.041413016096796026, rel=2e-5)
    assert r.STEP_K_EARLY == pytest.approx(rh.INC_K * rh.NORM_A0_256, rel=1e-12)


def test_band_excludes_bkm_and_hs_target():
    hi = r.TARGET_X + r.TOL_X
    assert hi < r.INC_M < rh.TARGET
    assert r.TARGET_X - r.TOL_X > rh.INC_K
    assert r.TOL_X == pytest.approx(0.25 * (rh.TARGET - r.TARGET_X))


def test_first_guess_brackets_with_bk_and_bkm():
    c = r.first_guess()
    assert c == pytest.approx(1.4037758512352088, abs=1e-9)
    assert 1.0 < c < r.C_M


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
    assert r.r_scale(ev, on, True) == "timing on D1 (b)'s scale"
    assert r.r_scale(no, {"a": None, "b": None}, True).startswith("none")
    assert r.r_scale(so, on, True).startswith("mixed")
    assert r.r_scale(ev, on, False).startswith("refused")
    assert r.r_scale(ev, {"a": 256, "b": 280}, True).startswith("refused")
    with pytest.raises(r.C8pjRuleRefused):
        r.r_scale({}, {}, True)
    assert r.r_j("timing on D1 (b)'s scale", "a transient on the finer grid").startswith("timing holds")
    assert r.r_j("timing on D1 (b)'s scale", "none on the finer grid").startswith("timing on B_K↑'s grid only")
    assert r.r_j("timing on D1 (b)'s scale", "mixed").startswith("timing on B_K↑'s grid only")
    assert r.r_j("none on D1 (b)'s scale", "a transient on the finer grid").startswith("not timing")
    assert r.r_j("refused: H-size_X failed", "none on the finer grid") == "refused"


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
