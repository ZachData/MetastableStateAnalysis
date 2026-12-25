"""X20g (thread X21): the pure parts of `trackC_writeup/x21g.py`."""
import numpy as np
import pytest

from trackC_writeup import x21g as xg

pytestmark = pytest.mark.pure


def test_parting_pairs_brute_force():
    rng = np.random.default_rng(0)
    U = rng.standard_normal((9, 6))
    ids = [5, 1, 2, 1, 3, 2, 1, 4, 5]          # pair (0, 8) excluded: i >= 1
    got = xg.parting_pairs(U, ids)
    V = U / np.linalg.norm(U, axis=1, keepdims=True)
    C = V - V.mean(0)
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    want = [1 - C[i] @ C[j] for i in range(1, 9) for j in range(i + 1, 9) if ids[i] == ids[j]]
    assert np.allclose(got, want) and len(got) == 4


def test_identical_rows_do_not_part():
    U = np.random.default_rng(1).standard_normal((6, 5))
    U[4] = U[2] * 3.0                            # same direction: the sphere map makes them equal
    assert xg.parting_pairs(U, [0, 1, 7, 2, 7, 3])[0] == pytest.approx(0.0, abs=1e-12)


def test_parting_refuses_empty():
    with pytest.raises(xg.X21gError):
        xg.parting({"a": np.zeros(0)})


def test_frozen_reads_only_the_x20g_section():
    proposed = "## X20f: x\n**Frozen 1** elsewhere\n\n## X20g: y\n**Proposed** only\n\n## Preflight\n"
    assert not xg.frozen(proposed)
    assert xg.frozen(proposed.replace("**Proposed** only", "**Frozen 2026-12-19 by the user** (246)"))


def test_null_check():
    assert xg.null_check(["as its controls"] * 4 + ["lower"])["pass"]
    assert not xg.null_check(["as its controls"] * 3 + ["lower", "higher"])["pass"]


def test_reading_of_the_frozen_rule():
    assert xg.reading_of("as its controls", "higher") == "the energy break needs the re-read block"
    assert xg.reading_of("lower", "as its controls") == "the energy break needs the transport block"
    assert xg.reading_of("lower", "higher") == "both"
    assert xg.reading_of("as its controls", "as its controls") == "neither, beyond damage"
