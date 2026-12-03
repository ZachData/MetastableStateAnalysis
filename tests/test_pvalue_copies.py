"""The registered p-values computed outside `core.nulls` agree with `core.nulls.p_from_null`.

Blocked 206 (a), 2026-12-03 (`/challenge-pr` on #434, finding 2): mutation testing covers
`core/nulls.py`, but P-ST1, CLAIM-B, P-I1 and P-I5 form their p-values with their own code. Those
modules are not edited here (their code hashes are pinned by registered gates and records); this
file checks that each copy returns `p_from_null`'s p on the same null, so a mutation-tested module
stands behind them. CLAIM-C's gate (`p1_mstate_tracking/replication_gate.py`) already calls
`p_from_null`, and its fast path is pinned to the gate (`tests/test_claim_c_homogeneity.py`).

The identity each test uses, and why it is exact rather than approximate:
* a weighted null (P-ST1) is the sample with each value repeated by its count;
* an enumerated null that contains the observation (P-I1 exhaustive, P-I5) gives
  #{all >= obs} / N = (#{others >= obs} + 1) / ((N - 1) + 1), since the observation is >= itself;
* a sampled null with the identity prepended (P-I1 sampled) is (#{others} + 1) / n_draws with
  n_draws = n_others + 1.
Equality is checked with `==`: both sides divide the same two integers.
"""
import numpy as np
import pytest

from core.nulls import p_from_null

pytestmark = pytest.mark.pure


def _ref(obs, draws, alternative):
    return p_from_null(obs, np.asarray(draws, dtype=np.float64), alternative=alternative)["p_value"]


# --- P-ST1: p7_motifs/steering_gate.p_from_distribution (a weighted, exact null) -------------

def test_p_st1_weighted_null_is_the_repeated_sample():
    from p7_motifs.steering_gate import ALTERNATIVE, RECIPROCAL_ALTERNATIVE, p_from_distribution
    assert (ALTERNATIVE, RECIPROCAL_ALTERNATIVE) == ("greater", "less")
    rng = np.random.default_rng(0)
    for _ in range(200):
        k = int(rng.integers(1, 12))
        values = np.round(rng.normal(size=k), 1)                    # rounding makes ties common
        counts = rng.integers(1, 6, size=k)
        obs = float(np.round(rng.normal(), 1))
        sample = np.repeat(values, counts)
        for alt in (ALTERNATIVE, RECIPROCAL_ALTERNATIVE):
            assert p_from_distribution(obs, values, counts, alt) == _ref(obs, sample, alt)


# --- CLAIM-B: core/changepoint_colocation._control_stats (the anchor arm's control null) ----

def test_claim_b_control_null_is_p_from_null():
    from core.changepoint_colocation import _control_stats
    rng = np.random.default_rng(1)
    for _ in range(100):
        c = np.round(rng.normal(size=int(rng.integers(19, 40))), 1)
        obs = float(np.round(rng.normal(), 1))
        r = _control_stats(obs, c, alpha=0.05)
        assert r["p_value"] == _ref(obs, c, "greater")
        assert r["p_reciprocal"] == _ref(obs, c, "less")


# --- P-I1 (and CLAIM-B's paired arm): core/changepoint_colocation.paired_colocation_arm ------

SWEEP = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000,
         8000, 13000, 23000, 33000, 43000, 63000, 83000, 103000, 123000, 143000]


def _step_curve(jump_at_index):
    v = np.zeros(len(SWEEP), dtype=float)
    v[jump_at_index + 1:] = 1.0
    return v


@pytest.mark.parametrize("n_units, exhaustive", [(6, True), (8, False)])
def test_p_i1_pairing_null_is_p_from_null_over_the_other_pairings(monkeypatch, n_units, exhaustive):
    """The arm's centroids are captured where it passes them to `pairing_floor_report` (a spy, so
    the arm runs unedited), and its statistic is rebuilt over the same pairings."""
    import core.changepoint_colocation as C
    seen = {}
    real = C.pairing_floor_report

    def spy(ca, cb, *a, **k):
        seen["ca"], seen["cb"] = np.array(ca), np.array(cb)
        return real(ca, cb, *a, **k)
    monkeypatch.setattr(C, "pairing_floor_report", spy)
    rng = np.random.default_rng(n_units)
    a = [_step_curve(int(j)) for j in rng.integers(2, 22, size=n_units)]
    b = [_step_curve(int(j)) for j in rng.integers(2, 22, size=n_units)]
    res = C.paired_colocation_arm(SWEEP, a, "rise", b, "rise", alpha=0.05,
                                  unit_name="layer", arm_name="copy-check")
    assert res["null_exhaustive"] is exhaustive
    perms, ex = C._pairing_permutations(n_units, C._SEED)
    assert ex is exhaustive and len(perms) == res["n_pairings"]
    stats = np.array([-np.mean(np.abs(seen["ca"] - seen["cb"][p])) for p in perms])
    assert stats[0] == res["observed"]                                  # the identity pairing
    assert res["p_value"] == _ref(stats[0], stats[1:], "greater")
    assert res["p_reciprocal"] == _ref(stats[0], stats[1:], "less")


# --- P-I5: p7_motifs/p_i5_gate (exact sign-flip nulls over all 2**n patterns) --------------

def test_p_i5_each_axis_is_p_from_null_over_the_other_sign_patterns():
    from p7_motifs.p_i5_gate import (enumerate_sign_patterns, intersection_union_pvalue,
                                     one_dimensional_pvalue)
    rng = np.random.default_rng(2)
    for n in (1, 3, 6, 9):
        patterns = enumerate_sign_patterns(n).astype(np.float64)
        obs_row = int(np.flatnonzero(np.all(patterns == 1.0, axis=1))[0])
        others = np.delete(np.arange(len(patterns)), obs_row)
        for _ in range(10):
            dg, dl = np.round(rng.normal(size=n), 1), np.round(rng.normal(size=n), 1)
            ref = []
            for d in (dg, dl):
                t = patterns @ d
                p = _ref(t[obs_row], t[others], "greater")
                assert one_dimensional_pvalue(d, "greater") == p
                ref.append(p)
            assert intersection_union_pvalue(dg, dl, "greater")["p_value"] == max(ref)


def test_p_i5_two_sided_is_p_from_null_two_sided_since_the_pooled_centre():
    """P-I5's two-sided axis is |t| >= |t_obs|, distance from 0. `p_from_null`'s is distance from
    the median of the draws and the observation (#435). A sign-flip null's pooled set is all 2**n
    patterns, symmetric about 0, so its median is 0 and the two agree exactly. Under the old
    draws-only centre they did not (235 of 300 random cases differed, 2026-12-03); so this test
    also pins #435's centre from a second direction."""
    from p7_motifs.p_i5_gate import enumerate_sign_patterns, one_dimensional_pvalue
    rng = np.random.default_rng(3)
    for n in (1, 2, 5, 8):
        patterns = enumerate_sign_patterns(n).astype(np.float64)
        obs_row = int(np.flatnonzero(np.all(patterns == 1.0, axis=1))[0])
        others = np.delete(np.arange(len(patterns)), obs_row)
        for _ in range(25):
            d = np.round(rng.normal(size=n), 1)
            t = patterns @ d
            assert one_dimensional_pvalue(d, "two-sided") == _ref(t[obs_row], t[others], "two-sided")
