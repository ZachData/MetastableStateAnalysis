"""
tests/test_core_nulls.py — Tests for core/nulls.py (core foundations
item 7: null distributions as first-class outputs).
"""

import numpy as np
import pytest

from core.nulls import (
    shuffled_dimension_null, label_permutation_null,
    sigma_from_null, nsigma_verdict,
)

# Tier: pure -- this module's whole test set passes with torch,
# transformers, scikit-learn and matplotlib all unimportable. Measured,
# not assumed; see pyproject.toml [tool.pytest.ini_options].markers.
pytestmark = pytest.mark.pure


def _mass_near_1(acts, threshold=0.9):
    n = acts.shape[0]
    G = acts @ acts.T
    iu = np.triu_indices(n, k=1)
    return float((np.abs(G[iu]) > threshold).mean())


def _joint_direction_clusters(n=40, d=8, noise=0.15, seed=0):
    """
    Two clusters along random (non-axis-aligned) unit directions. Deliberately
    NOT a single dominant coordinate (e.g. X[:, 0] = +-1): that construction
    gives mass_near_1 = 1.0 under any row permutation (abs-value pair-counting
    on a rank-1 structure is permutation-invariant), so it wouldn't distinguish
    "structure destroyed" from "structure trivially preserved." The joint
    multi-dimension direction below is what shuffled_dimension_null is
    actually meant to destroy: correlation *across* dimensions.
    """
    rng = np.random.default_rng(seed)
    u1 = rng.standard_normal(d); u1 /= np.linalg.norm(u1)
    u2 = rng.standard_normal(d); u2 /= np.linalg.norm(u2)
    X = np.zeros((n, d))
    X[: n // 2] = u1
    X[n // 2 :] = u2
    X += rng.standard_normal((n, d)) * noise
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X


class TestShuffledDimensionNull:
    def test_shape(self):
        X = _joint_direction_clusters()
        null = shuffled_dimension_null(X, _mass_near_1, n_shuffles=50, rng=np.random.default_rng(1))
        assert null.shape == (50,)

    def test_destroys_joint_cluster_structure(self):
        X = _joint_direction_clusters()
        observed = _mass_near_1(X)
        null = shuffled_dimension_null(X, _mass_near_1, n_shuffles=100, rng=np.random.default_rng(1))
        assert null.mean() < observed

    def test_renormalize_false_skips_normalization(self):
        X = _joint_direction_clusters()
        null_norm = shuffled_dimension_null(
            X, _mass_near_1, n_shuffles=20, renormalize=True, rng=np.random.default_rng(2)
        )
        null_raw = shuffled_dimension_null(
            X, _mass_near_1, n_shuffles=20, renormalize=False, rng=np.random.default_rng(2)
        )
        # Same rng draws, different post-processing -> generally different values.
        assert not np.array_equal(null_norm, null_raw)


class TestLabelPermutationNull:
    def test_shape(self):
        X = _joint_direction_clusters()
        labels = np.array([0] * 20 + [1] * 20)

        def frac(acts, lbls):
            return float((lbls == 0).mean())

        null = label_permutation_null(X, labels, frac, n_permutations=30, rng=np.random.default_rng(3))
        assert null.shape == (30,)

    def test_real_labeling_beats_permuted_labels(self):
        X = _joint_direction_clusters()
        labels = np.array([0] * 20 + [1] * 20)

        def cluster_internal_fraction(acts, lbls):
            n = acts.shape[0]
            G = acts @ acts.T
            iu = np.triu_indices(n, k=1)
            high = np.abs(G[iu]) > 0.9
            if high.sum() == 0:
                return 0.0
            same = (lbls[iu[0]] == lbls[iu[1]])
            return float((high & same).sum() / high.sum())

        observed = cluster_internal_fraction(X, labels)
        null = label_permutation_null(
            X, labels, cluster_internal_fraction, n_permutations=200, rng=np.random.default_rng(4)
        )
        assert observed > null.mean()


class TestSigmaFromNull:
    def test_basic_fields(self):
        null = np.random.default_rng(0).standard_normal(500)
        summary = sigma_from_null(3.0, null)
        assert summary["observed"] == 3.0
        assert summary["n_null"] == 500
        assert summary["z_score"] > 0

    def test_observed_at_null_mean_is_near_50th_percentile(self):
        null = np.random.default_rng(0).standard_normal(2000)
        summary = sigma_from_null(float(np.mean(null)), null)
        assert 45 <= summary["percentile"] <= 55

    def test_degenerate_null_gives_nan_zscore_not_a_crash(self):
        null = np.full(50, 0.42)
        summary = sigma_from_null(0.9, null)
        assert np.isnan(summary["z_score"])


class TestNsigmaVerdict:
    def test_significant_flag_and_string(self):
        null = np.random.default_rng(0).standard_normal(500)
        verdict = nsigma_verdict(10.0, null, sigma_threshold=2.0)
        assert verdict["significant"] is True
        assert "σ from null" in verdict["verdict_str"]

    def test_not_significant_below_threshold(self):
        null = np.random.default_rng(0).standard_normal(500)
        verdict = nsigma_verdict(float(np.mean(null)), null, sigma_threshold=2.0)
        assert verdict["significant"] is False

    def test_degenerate_null_not_significant(self):
        null = np.full(50, 0.42)
        verdict = nsigma_verdict(0.9, null)
        assert verdict["significant"] is False
        assert verdict["verdict_str"] == "nanσ from null (not significant)"


# ---------------------------------------------------------------------------
# Mutation gaps (2026-12-02, STATE Blocked 204 (a)): each test kills mutants of
# core/nulls.py that survived its first `mutmut run`; the equivalent ones are in
# tools/mutation_accepted.json with their reasons.
# ---------------------------------------------------------------------------

import core.nulls as nl


class TestMutationGaps:

    def test_rng_or(self):
        g = np.random.default_rng(0)
        assert nl._rng_or(g) is g
        assert isinstance(nl._rng_or(None), np.random.Generator)

    def test_shuffled_dimension_null_defaults_seed_and_norms(self):
        X = np.random.default_rng(1).normal(size=(6, 4)) * 0.01      # rows far below unit norm
        norms = lambda Y: float(np.mean(np.linalg.norm(Y, axis=1)))
        out = nl.shuffled_dimension_null(X, norms)
        assert out.shape == (200,) and np.allclose(out, 1.0)         # default count, renormalised per row
        first = lambda Y: float(Y[0, 0])
        a = nl.shuffled_dimension_null(X, first, 5, rng=np.random.default_rng(7))
        b = nl.shuffled_dimension_null(X, first, 5, rng=np.random.default_rng(7))
        assert np.array_equal(a, b)                                  # the caller's generator is used
        ints = np.arange(12).reshape(4, 3)
        dt = lambda Y: float(Y.dtype == np.float64)
        assert np.all(nl.shuffled_dimension_null(ints, dt, 3, renormalize=False) == 1.0)

    def test_label_permutation_null_defaults_and_seed(self):
        X, lab = np.zeros((5, 2)), np.array([0, 0, 1, 1, 2])
        first = lambda A, L: float(L[0])
        assert nl.label_permutation_null(X, lab, first).shape == (200,)
        a = nl.label_permutation_null(X, lab, first, 20, rng=np.random.default_rng(3))
        b = nl.label_permutation_null(X, lab, first, 20, rng=np.random.default_rng(3))
        assert np.array_equal(a, b)

    def test_label_permutation_null_within(self):
        X = np.zeros((4, 2))
        first = lambda A, L: float(L[0])
        lab = np.array([5, 6, -1, -1])                               # exactly two permutable tokens
        out = nl.label_permutation_null_within(X, lab, first, rng=np.random.default_rng(0))
        assert out.shape == (200,) and set(out) == {5.0, 6.0}
        a = nl.label_permutation_null_within(X, lab, first, 30, rng=np.random.default_rng(4))
        b = nl.label_permutation_null_within(X, lab, first, 30, rng=np.random.default_rng(4))
        assert np.array_equal(a, b)
        both = lambda A, L: float(A.sum() + L.sum())
        one = np.array([7, -1, -1, -1])                              # one token: the metric, unpermuted
        assert np.all(nl.label_permutation_null_within(np.ones((4, 2)), one, both, 3) == 8.0 + 4.0)

    def test_sigma_from_null_values_and_keys(self):
        s = nl.sigma_from_null(5.0, [-1.0, 3.0])                     # mean 1, std 2
        assert s["z_score"] == 2.0 and s["null_mean"] == 1.0 and s["null_std"] == 2.0
        assert nl.sigma_from_null(1.5, [0.0, 1.0])["z_score"] == 2.0  # std 0.5, under 1
        assert nl.sigma_from_null(1.0, [0.0, 1.0, 2.0, 3.0])["percentile"] == 50.0   # ties count
        tiny = nl.sigma_from_null(1.0, [0.0, 2e-9])
        assert tiny["null_std"] == 1e-9 and np.isnan(tiny["z_score"])   # at the guard: undefined

    def test_nsigma_verdict(self):
        v = nl.nsigma_verdict(1.5, [0.0, 1.0])                       # z exactly 2.0, the default bar
        assert v["significant"] is True and v["sigma_threshold"] == 2.0
        assert v["verdict_str"] == "2.0σ from null (significant)"
        w = nl.nsigma_verdict(1.25, [0.0, 1.0])                      # z 1.5
        assert w["verdict_str"] == "1.5σ from null (not significant)"
        assert nl.nsigma_verdict(1.0, [1.0, 1.0])["verdict_str"] == "nanσ from null (not significant)"

    NOTE = ("resolution is 1/(n_draws+1), the limit of THIS SAMPLE. On a "
            "discrete statistic the smallest p the DESIGN can express is set "
            "by the data's marginals and is often far larger; see this "
            "function's docstring and p_t1_attainable_floor / "
            "p_m1_attainable_floor.")

    def test_p_from_null_refusals_and_single_draw(self):
        with pytest.raises(ValueError, match="^null_values is empty; a p-value needs a sampled null$"):
            nl.p_from_null(1.0, [])
        with pytest.raises(ValueError, match="^null_values contains no finite draws$"):
            nl.p_from_null(1.0, [np.nan, np.inf])
        with pytest.raises(ValueError, match=r"^observed statistic is not finite: nan$"):
            nl.p_from_null(float("nan"), [1.0])
        one = nl.p_from_null(1.0, [0.0])                             # a single draw is a valid null
        assert one["p_value"] == 0.5 and one["n_null_finite"] == 1

    def test_p_from_null_two_sided_resolution_floor_and_keys(self):
        f = [0.0, 1.0, 2.0, 3.0, 10.0]                               # draws' median 2; with 4.0, 2.5
        r = nl.p_from_null(4.0, f, alternative="two-sided")          # |f-2.5| >= 1.5: 0, 1 and 10
        assert r["p_value"] == 4.0 / 6.0 and r["resolution"] == 1.0 / 6.0   # draws-only centre gave 0.5
        assert r["alternative"] == "two-sided" and r["at_resolution_floor"] is False
        top = nl.p_from_null(11.0, f)                                # above every draw: p = 1/6
        assert top["p_value"] == top["resolution"] and top["at_resolution_floor"] is True
        assert top["_resolution_note"] == self.NOTE

    def test_p_from_null_two_sided_is_valid_given_the_pooled_sample(self):
        """Under H0 each pooled value is the observation with probability 1/(n+1); a valid p has
        #{j: p_j <= k/(n+1)} <= k for every k (tools/math_checks/two_sided_centre.py). With the
        draws-only centre the pool [729, -212] gives p = 1/2 for both choices (2 > 1)."""
        rng = np.random.default_rng(7)
        for n in (1, 2, 4, 7):
            for _ in range(25):
                pool = rng.permutation(1000)[: n + 1].astype(float)
                ps = [nl.p_from_null(pool[j], np.delete(pool, j), alternative="two-sided")["p_value"]
                      for j in range(n + 1)]
                for k in range(1, n + 2):
                    assert sum(p <= k / (n + 1) + 1e-12 for p in ps) <= k
        ps = [nl.p_from_null(a, [b], alternative="two-sided")["p_value"] for a, b in ((729.0, -212.0), (-212.0, 729.0))]
        assert ps == [1.0, 1.0]

    def test_sigma_from_null_refuses_empty_and_nan_poisons_the_percentile(self):
        with pytest.raises(ValueError, match="^null_values is empty; a summary needs a sampled null$"):
            nl.sigma_from_null(1.0, [])
        s = nl.sigma_from_null(5.0, [1.0, 2.0, np.nan])               # was 66.7: nan in the denominator
        assert np.isnan(s["percentile"]) and np.isnan(s["null_mean"]) and s["n_null"] == 3
        assert np.isnan(nl.sigma_from_null(np.nan, [1.0, 2.0])["percentile"])    # was 0.0
        with np.errstate(invalid="ignore"):                         # inf - inf in the std
            assert nl.sigma_from_null(5.0, [1.0, np.inf])["percentile"] == 50.0   # inf is a value, not missing

    def test_p_from_null_tolerant_passthrough_and_tolerance(self):
        with pytest.raises(ValueError, match="^null_values contains no finite draws$"):
            nl.p_from_null_tolerant(1.0, [np.nan])
        with pytest.raises(ValueError, match="alternative must be"):
            nl.p_from_null_tolerant(1.0, [np.nan], alternative="bogus")
        assert nl.p_from_null_tolerant(1.0, [1.0])["n_ties"] == 1   # one finite draw still snaps
        assert nl.p_from_null_tolerant(1e6, [0.0, 1.0])["tie_tolerance"] == 1e-9 * 1e6
        assert nl.p_from_null_tolerant(0.5, [1e6])["tie_tolerance"] == 1e-9 * 1e6
        assert nl.p_from_null_tolerant(0.5, [0.1])["tie_tolerance"] == 1e-9
        at = nl.p_from_null_tolerant(0.5, [0.25, 0.75], rtol=0.25)   # both exactly tol away
        assert at["n_ties"] == 2 and at["tie_tolerance"] == 0.25

    def test_p_from_null_tolerant_leaves_the_callers_array_alone(self):
        draws = np.array([1.0 + 1e-12, 3.0])
        nl.p_from_null_tolerant(1.0, draws)
        assert draws[0] == 1.0 + 1e-12                              # snapped on a copy

    def test_none_draws_are_missing_not_errors(self):
        """A draw stored as JSON null arrives as None; the float64 conversion makes it nan, dropped as
        non-finite (and a mean over it nan), rather than an object array that cannot be compared."""
        r = nl.p_from_null(2.0, [None, 1.0, 3.0])
        assert r["n_null_dropped"] == 1 and r["p_value"] == 2.0 / 3.0
        t = nl.p_from_null_tolerant(2.0, [None, 1.0, 3.0])
        assert t["n_null_dropped"] == 1 and t["n_ties"] == 0
        assert np.isnan(nl.sigma_from_null(1.0, [None, 1.0])["null_mean"])

    def test_p_from_null_tolerant_empty_null_refused_as_empty(self):
        with pytest.raises(ValueError, match="^null_values is empty; a p-value needs a sampled null$"):
            nl.p_from_null_tolerant(1.0, [])
