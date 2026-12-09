"""C8′ (s2⁸) (`design-C8ps2h.md`): R_skip, with the design's calibration on (s1′h)'s own per-item S."""
import numpy as np
import pytest

from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps2h as sk

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

#: per-item S at τ 9.61e-05 from `2026-12-09-s1h/s/BKd158w5_R/reading.json` (sha256 ada91c38dd48) and
#: `…/BKd158w6_R/reading.json` (8e50be9309ea)
W5 = [0, -1, 1, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, 0, 0, -3, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 6, 0, 0, 2, 2,
    0, 0, 0, 0, 0, 0, 6, 0, 1, 0, 0, -3, 0, 0, 0, -1, 0, -1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
    0, 1, -1, 0, -2, -2, 0, 0, 3, 0, 1, 1, 0, 0, 0, 2, 0, 4, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 0, 0, 1, 0,
    0, -1, 0, 0, 0, 0, 0, 6, 0, 0, 1, 0, 2, 0, 1, -3, 0, 0, -1, 1, 0, 0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 1,
    1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, -1, 1, 0, 0, 1, 0, 0, 0, 0, 2, 0, 1, 0, 0, 0, 0, 0, 1, 0, 4, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 2, 1, 0, 2, 4, 1, 0, 0, 0, 0, 0, 7, 2, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0,
    0, 0, 0, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 1, 1, 0, 0, 0, 0,
    0, 0, 0, 1, 0, -4, 0, 0, 0, 0, 0, 0, 0, 0, 3, -1]
W6 = [0, 4, 4, 0, 2, 0, 0, 4, 1, 2, 1, 1, 5, 2, 0, 1, 2, -3, 1, 1, 0, 0, 2, 1, 1, 0, 5, 0, 7, 0, 0, 6, 4, 0,
    1, 0, 0, 1, 1, 10, 0, 2, 1, 1, -1, 0, 1, 0, 1, 1, -1, 1, 0, 2, 0, 4, 0, 3, 6, 0, 0, 7, 0, 1, 4, 2, 1, 2,
    3, -1, 0, -2, -2, 0, 1, 6, 0, 0, 3, 0, 1, 1, 2, 2, 4, 4, 0, 3, 1, 4, 2, 4, 1, 0, 1, 0, 3, 1, 0, 5, 2, 0,
    4, 1, 0, 0, 1, 2, 7, 2, 0, 2, 0, 7, 2, 3, -3, 2, 0, 6, 1, 0, 2, 2, 0, 2, 2, 3, -1, 1, 4, 0, 0, 2, 3, 3,
    4, 1, 4, 0, 2, 1, 1, 3, 1, 3, 1, 4, 0, 1, 0, 1, 1, 0, 0, 1, 3, 3, 0, 5, 0, 8, 0, 1, 0, 2, 1, 7, 0, 0, 0,
    5, 1, 0, 2, 0, 0, 7, 4, 0, 6, 6, 6, 3, 0, 1, 2, 0, 7, 5, 0, 0, 0, 1, 0, 0, 2, 2, 3, 1, 0, 1, 0, 0, 3, 0,
    4, 2, 7, 0, 1, 0, 2, 0, 1, 1, 0, 0, 2, 0, 0, 6, 0, 0, 3, 0, 0, 4, 0, 5, 3, 2, 1, 0, 6, 1, 2, 0, 3, 0, 7,
    1, 0, 5, 4, -4, 2, 2, 0, 0, 0, 0, 2, 0, 4, -3]
S5, S6 = float(np.mean(W5)), float(np.mean(W6))


def test_items_are_the_pinned_means():
    assert len(W5) == len(W6) == 256 and S5 == 0.31640625 and S6 == 1.62890625


def test_calibration_planted_w5_and_w6():
    """X planted as w5's items reads "the count", as w6's "update 262" (the design's calibration)."""
    assert sk.r_skip(True, W5, S5, S6)["R_skip"] == sk.COUNT
    assert sk.r_skip(True, W6, S5, S6)["R_skip"] == sk.U262


def test_boundary_mix_is_recorded_not_asserted():
    mix = W5[:128] + W6[128:]
    r = sk.r_skip(True, mix, S5, S6)
    assert r["R_skip"] in (sk.U262, sk.COUNT, sk.NOT_SEP) and abs(r["S"] - r["mid"]) < 0.3


def test_cuts_and_check_failed():
    hi = [x + 3 for x in W5]                                  # far above S6: CI clears S5, mean ≥ mid
    assert sk.r_skip(True, hi, S5, S6)["R_skip"] == sk.U262
    lo = [x - 3 for x in W6]                                  # far below: count
    assert sk.r_skip(True, lo, S5, S6)["R_skip"] == sk.COUNT
    assert sk.r_skip(False, W6, S5, S6)["R_skip"] == s1.CHECK_FAILED
    noisy = [0] * 253 + [100] * 3                             # mean 1.17 ≥ mid, CI wide: low end ≤ S5
    r = sk.r_skip(True, noisy, S5, S6)
    assert r["ci"][0] <= S5 and r["R_skip"] == sk.NOT_SEP
    with pytest.raises(sk.C8ps2hRefused):
        sk.r_skip(True, W5, S6, S5)


def test_boot_ci_is_seeded():
    assert sk.boot_ci(W6) == sk.boot_ci(W6) and sk.boot_ci(W6)[0] < S6 < sk.boot_ci(W6)[1]
