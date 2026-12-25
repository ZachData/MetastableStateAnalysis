"""C5 M1af (`trackC_writeup/c5_m1af.py`): the all-token mean ablation's matrix, the windows, the depth bands."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1af as af  # noqa: E402


def test_mean_matrix_keeps_position_0_and_equalises_the_rest():
    P = af.mean_matrix(5)
    o = np.random.default_rng(0).standard_normal((5, 3)).astype(np.float32)
    new = P @ o
    assert np.array_equal(new[0], o[0])
    assert np.allclose(new[1:], o[1:].mean(0), atol=1e-6)
    assert np.allclose(P.sum(1), 1.0)
    assert af.mean_matrix(1).tolist() == [[1.0]]


def test_windows_and_bands_are_the_design_s():
    assert af.P_WINDOWS == {"M6-12": ("M", (6, 12)), "M12-18": ("M", (12, 18)), "M18-24": ("M", (18, 24))}
    assert af.Z_WINDOWS == {**af.P_WINDOWS, "A6-12": ("A", (6, 12))}
    assert af.STEPS == (512, 1000) and af.READ_STEP == 1000 and af.DRAWS == 3 and af.SEEDS == (0, 1, 4)
    covered = sorted(t for lo, hi in af.BANDS.values() for t in range(lo, hi + 1))
    assert covered == list(range(1, 24))


def test_band_split_sums_to_drops_of(monkeypatch):
    rng = np.random.default_rng(1)
    # a synthetic (25, 24) moment series whose energy falls at some transitions
    m = np.abs(rng.standard_normal((25, 24))) * 0.01
    m[:, 0] = np.linspace(0.9, 0.2, 25) + 0.05 * rng.standard_normal(25)
    M = {(0, 1000, p): {"variants": {"base": {"raw": m.tolist()}}} for p in af.V1}
    b = af.band_split(M, 0, 1000, "base", "raw", 1.0)
    n, S = af.m1ad.drops_of(M, 0, 1000, "base", "raw", 1.0)
    from trackC_writeup.c5_m1_moments import drop_split, energy
    s24 = sum(-d["dE"] / abs(energy(m, 1.0)[d["t"] - 1]) for d in drop_split(m, 1.0) if d["t"] == 24) * len(af.V1)
    assert np.isclose(sum(b.values()) + s24, S)
