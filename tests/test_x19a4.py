"""X19a⁗'s rule (`trackC_writeup/design-X19a4.md`)."""
import numpy as np
import pytest

from trackC_writeup import x19a4 as m

pytestmark = pytest.mark.pure


def test_seed_label_walks_outward():
    hi, lo, mid = [0.8, 1.2], [0.1, 0.3], [0.3, 0.7]
    ref = [0.1, 0.2]
    assert m.seed_label(ref, [hi, hi, hi, hi]) == "reaches 50"
    assert m.seed_label(ref, [lo, hi, hi, hi]) == "stops at 10"
    assert m.seed_label(ref, [hi, hi, lo, lo]) == "stops by 30"
    assert m.seed_label(ref, [hi, mid, lo, lo]) == "unclear"
    assert m.seed_label([-0.1, 0.2], [hi, hi, hi, hi]) == "not targeted"


def test_rho_reads_a_planted_step():
    rng = np.random.default_rng(0)
    d = np.zeros((40, 3, 50)) + rng.normal(0, 0.01, (40, 3, 50))
    d[:, :, :30] += 1.0                                       # depth 1 over PCs 1–30, 0 beyond
    rc = m.rho_ci(d, m.BLOCKS, np.random.default_rng(1), n=200)
    assert np.allclose(rc["rho"], [1, 1, 0, 0], atol=0.05)
    assert m.seed_label(rc["delta_ref_ci"], rc["rho_ci"]) == "stops by 30"


def test_reading():
    assert m.reading({str(i): "stops by 20" for i in range(6)}) == "stops by 20"
    labs = {**{str(i): "stops by 20" for i in range(4)}, **{str(i + 4): "stops by 30" for i in range(4)}}
    assert m.reading(labs) == "mixed"
    assert m.reading({str(i): "unclear" for i in range(10)}) == "too few"


def test_negative_reference_is_not_read():
    # #489 code review: a δ_ref CI wholly below 0 would flip ρ's sign and read as a stop
    assert m.seed_label([-0.05, -0.02], [[-3.0, -2.0]] * 4) == "reference negative"
    assert m.reading({str(i): "reference negative" for i in range(10)}) == "too few"
