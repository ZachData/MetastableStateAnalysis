"""C5 M1n (`design-C5m1n.md`): the null, the surrogate calibration, and the labels, on planted clouds."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1n as n
from trackC_writeup.c5_m1x import moments


def test_null_matches_lower_moments_of_a_gaussian_cloud():
    cl = n.planted_series("gauss", seed=0, n=300, d=48)
    mc = np.array([moments(U @ U.T) for U in cl])
    mn, sd = n.cloud_series_null(cl, seed=1, device="cpu")
    for k in (0, 1):                       # m1, m2 within 25 % (design C3), states 5..24
        assert np.median(np.abs(mn[5:, k] / mc[5:, k] - 1)) < 0.25
    assert np.all(sd >= 0) and mn.shape == (25, n.K)


def test_common_random_numbers_give_one_null_to_an_unchanging_cloud():
    U = n.planted_series("gauss", seed=2, n=150, d=32)[3]
    mn, _ = n.cloud_series_null([U] * 5, seed=3, device="cpu")
    assert np.allclose(mn, mn[0], rtol=1e-12)    # a fresh Z per state would give five different nulls


def test_excess_and_labels():
    real = {"thin": False, "drops": 50, "D": 0.40, "rho": 0.9, "s3p": 0.7, "e3p": 0.3}
    surr = {"thin": False, "drops": 300, "D": 0.05, "rho": 0.8, "s3p": 0.3, "e3p": 0.25}
    e = n.excess(real, surr)
    assert e["E_D"] == pytest.approx(0.35) and n.label(e) == "beyond second order"
    for d, lab in ((0.0, "second order"), (0.09, "second order"), (0.15, "graded"), (-0.15, "below the null"),
                   (0.2, "beyond second order")):
        assert n.label({"thin": False, "E_D": d}) == lab
    assert n.label(n.excess({"thin": True, "drops": 3}, surr)) == "not read"


def test_sentence_needs_two_of_three():
    assert n.sentence(["graded", "graded", "second order"]) == "graded"
    assert n.sentence(["graded", "second order", "beyond second order"]) == "mixed"
    assert n.sentence(["not read", "not read", "graded"]) == "mixed"


def test_calibration_reads_a_planted_null_and_effect_on_cpu():
    cal = n.calibrate(beta=3.5, n_prompts=3, device="cpu")
    assert abs(cal["gauss"]["E_D"]) < n.D_SECOND
    assert cal["clusters"]["E_D"] >= n.D_BEYOND
