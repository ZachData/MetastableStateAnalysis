"""Registered p-values formed outside `core.nulls`, checked against `core.nulls.p_from_null`.

Blocked 206 (a), 2026-12-03. Mutation testing covers `core/nulls.py` (`/challenge-pr` on #434,
finding 2); this file checks that each active registered prediction whose adjudicated p is formed
by its own code returns `p_from_null`'s p on the same null. The modules are not edited: registered
gates and records pin their code hashes.

Traced over every `active` entry in `claims/registry.json` (2026-12-03; `/challenge-pr` on #437,
finding 1): forms its own p and is tested here: CLAIM-B (`_control_stats`), P-I1 and CLAIM-B's
paired arm (`paired_colocation_arm`), P-I5 (`p_i5_gate`), P-AB1 (`patching_gate.signflip_arm`,
which does NOT agree: see its test), P-I3 (`cross_head_gate.exact_rank_arm`). Already calls
`p_from_null` on its adjudicated path: P-ST1's gate, CLAIM-C, P-T1, P-M1, P6-R2, P6-R4, P-S1.
No permutation p: P-A5 (an exact binomial), P-H1 (none, by design), the P-SCH rows (calibration
labels), P-I2 (an n-sigma reading), P-gamma1/2, P-SA1, P-I4, P-I7, CLAIM-A (no built null).
Not on an adjudicated path: `core/qk_offset_null.offset_shuffled_null` (P-I1's registry text names
it; motif clearing, `p_from_null`'s formula by inspection).

The identity each test uses, and why it is exact rather than approximate:
* a weighted null (P-ST1's diagnostic) is the sample with each value repeated by its count;
* an enumerated null that contains the observation (P-I1 exhaustive, P-I5, P-I3) gives
  #{all >= obs} / N = (#{others >= obs} + 1) / ((N - 1) + 1), since the observation is >= itself;
* a sampled null with the identity prepended (P-I1 sampled) is (#{others} + 1) / n_draws with
  n_draws = n_others + 1.
Equality is `==` where both sides divide the same two integers; P-I3 sums float probabilities.
"""
import numpy as np
import pytest

from core.nulls import p_from_null

pytestmark = pytest.mark.pure


def _ref(obs, draws, alternative):
    return p_from_null(obs, np.asarray(draws, dtype=np.float64), alternative=alternative)["p_value"]


# --- P-ST1's diagnostic: steering_gate.p_from_distribution (its gate calls p_from_null) -------

def test_p_st1_label_permutation_diagnostic_is_the_repeated_sample():
    """Not P-ST1's adjudicated path (`label_permutation_diagnostic`, "never adjudicated"; the gate
    calls `p_from_null`, #437 finding 2); kept because it says it forms p as `p_from_null` does."""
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


@pytest.mark.parametrize("n_units, exhaustive, seed", [(n, n <= 7, s) for n in (5, 6, 7, 8, 10)
                                                      for s in (0, 1, 2)])
def test_p_i1_pairing_null_is_p_from_null_over_the_other_pairings(monkeypatch, n_units, exhaustive,
                                                                  seed):
    """The arm's centroids are captured where it passes them to `pairing_floor_report` (a spy, so
    the arm runs unedited), and its statistic is rebuilt over the same pairings."""
    import core.changepoint_colocation as C
    seen = {}
    real = C.pairing_floor_report

    def spy(ca, cb, *a, **k):
        seen["ca"], seen["cb"] = np.array(ca), np.array(cb)
        return real(ca, cb, *a, **k)
    monkeypatch.setattr(C, "pairing_floor_report", spy)
    rng = np.random.default_rng(100 * n_units + seed)
    a = [_step_curve(int(j)) for j in rng.integers(2, 22, size=n_units)]
    b = [_step_curve(int(j)) for j in rng.integers(2, 22, size=n_units)]
    res = C.paired_colocation_arm(SWEEP, a, "rise", b, "rise", alpha=0.05,
                                  unit_name="layer", arm_name="copy-check")
    assert res["null_exhaustive"] is exhaustive
    perms, ex = C._pairing_permutations(n_units, C._SEED)
    assert ex is exhaustive and len(perms) == res["n_pairings"]
    # The arm's own statistic (exact, then rounded once; tested against rationals in
    # test_changepoint_colocation.py): this test is about how p is formed from it.
    stats = np.array([C._pairing_statistic(seen["ca"], seen["cb"][p]) for p in perms])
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


# --- P-AB1: p7_motifs/patching_gate.signflip_arm -- counts the observation twice --------------

def _p_ab1_case(n, seed):
    from p7_motifs import patching_gate as G
    rng = np.random.default_rng(seed)
    d = np.abs(rng.normal(size=(n, 2))) * np.where(rng.random((n, 1)) < 0.8, 1.0, -1.0)
    r = G.signflip_arm(d, "prompt", 0.5)
    pats, _ = G._sign_patterns(n, G._SEED)
    contrib = np.sign(d).sum(axis=1)
    stats, obs = pats @ contrib, float(contrib.sum())
    ident = int(np.flatnonzero(np.all(pats == 1.0, axis=1))[0])
    return r, obs, np.delete(stats, ident)


@pytest.mark.parametrize("n", [7, 25])                                 # exhaustive, sampled
def test_p_ab1_is_one_count_more_conservative_than_p_from_null(n):
    """`_sign_patterns` puts the identity in the pattern list, and `signflip_arm` adds +1 to the
    numerator and denominator again: p = (k + 2) / (N + 2) over the N non-identity patterns, where
    p_from_null gives (k + 1) / (N + 1). Conservative, never anti-conservative, but its floor at 7
    prompts is 2/129, not 1/128, so alpha 0.05 needs 6 informative prompts, not 5. P-AB1 is
    registered and unscored; the fix is the user's (STATE Blocked 208). This test pins the
    current form so a change to it is seen."""
    for seed in range(5):
        r, obs, others = _p_ab1_case(n, seed)
        k = int(np.sum(others >= obs - 1e-12))
        assert r["p_value"] == (k + 2) / (others.size + 2)
        assert r["p_value"] > _ref(obs, others, "greater")


@pytest.mark.xfail(strict=True, reason="P-AB1 counts the observation twice (Blocked 208); "
                                       "XPASS here means it was fixed: update both P-AB1 tests")
def test_p_ab1_equals_p_from_null():
    r, obs, others = _p_ab1_case(7, 0)
    assert r["p_value"] == _ref(obs, others, "greater")


# --- P-I3: p7_motifs/cross_head_gate.exact_rank_arm (an exact convolution over matched sets) --

def test_p_i3_exact_rank_null_is_p_from_null_over_the_other_assignments():
    """Each set's observed member contributes its mid-rank; under H0 any member is equally likely
    to be the induction head. Enumerating every assignment (one member per set) gives the null of
    the rank sum; the observed assignment is member 0 in every set. Float sums: approx at 1e-12."""
    import itertools
    from p7_motifs.cross_head_gate import _mid_ranks_doubled, exact_rank_arm
    rng = np.random.default_rng(4)
    for _ in range(40):
        n_sets, m = int(rng.integers(1, 5)), int(rng.integers(1, 4))
        values = np.round(rng.normal(size=n_sets * (m + 1)), 1)        # ties within a set happen
        sets = [(k * (m + 1), list(range(k * (m + 1) + 1, (k + 1) * (m + 1)))) for k in range(n_sets)]
        atoms = [_mid_ranks_doubled(np.array([values[i]] + [values[j] for j in c])) for i, c in sets]
        sums = np.array([sum(a[t] for a, t in zip(atoms, pick))
                         for pick in itertools.product(*[range(a.size) for a in atoms])], dtype=float)
        obs = float(sums[0])                                           # pick (0, 0, ...): observed
        r = exact_rank_arm(values, sets)
        assert r["p_greater"] == pytest.approx(_ref(obs, sums[1:], "greater"), rel=1e-12, abs=0)
        assert r["p_less"] == pytest.approx(_ref(obs, sums[1:], "less"), rel=1e-12, abs=0)
