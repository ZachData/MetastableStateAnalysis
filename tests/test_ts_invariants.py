"""X16 (`tools/ts_invariants.py`): the conserved quantity, the small-core identities, the off rule and the readings, on
synthetic factors (no checkpoints)."""
import math

import numpy as np
import pytest

from tools import ts_invariants as x

pytestmark = pytest.mark.pure


def test_the_planted_checks_pass_gd_keeps_psi_and_adamw_does_not():
    r = x.toy()
    assert r["pass"], r
    assert r["gd"]["drift"] <= 0.01 and r["adamw"]["drift"] >= 0.1


def test_small_core_identities_match_the_full_matrices():
    rng = np.random.default_rng(1)
    A, B = rng.standard_normal((40, 6)), rng.standard_normal((6, 40))
    assert x.sym_fraction(A, B) == pytest.approx(x.sym_fraction_direct(A, B), abs=1e-12)
    s = np.linalg.svd(A @ B, compute_uv=False)[:6]
    assert np.allclose(x.singular_values(A, B), s)
    assert x.stable_rank(s) == pytest.approx(np.linalg.norm(A @ B) ** 2 / np.linalg.norm(A @ B, 2) ** 2)
    assert x.stable_rank_rows(B) == pytest.approx(np.linalg.norm(B) ** 2 / np.linalg.norm(B, 2) ** 2)
    nz = np.linalg.eigvals(A @ B)
    nz = nz[np.abs(nz) > 1e-8]
    assert x.real_share(A, B) == pytest.approx(np.mean(np.abs(nz.imag) < 1e-8))


def test_a_symmetric_product_reads_one_and_a_rotation_near_zero():
    U = np.linalg.qr(np.random.default_rng(2).standard_normal((20, 4)))[0]
    assert x.sym_fraction(U, U.T) == pytest.approx(1.0)
    J = np.zeros((4, 4))
    J[0, 1], J[1, 0], J[2, 3], J[3, 2] = 1, -1, 1, -1
    assert x.sym_fraction(U @ J, U.T) == pytest.approx(0.0, abs=1e-12)


def _head(rng, d=64, dh=64):
    return {"Q": rng.standard_normal((dh, d)), "K": rng.standard_normal((dh, d)), "V": rng.standard_normal((dh, d)),
            "O": rng.standard_normal((d, dh)), "Vg": rng.standard_normal((dh, d)), "bQ": np.zeros(dh),
            "bK": np.zeros(dh), "bV": np.zeros(dh)}


def test_head_record_on_pure_decay_reads_no_drift_and_every_pair_off():
    rng = np.random.default_rng(3)
    f0 = _head(rng, d=96)
    keep = math.exp(-2 * x.LAM * 5.0)
    k = math.sqrt(keep)
    f = {n: v * k for n, v in f0.items()}
    f["Vg"] = f0["Vg"] * k
    r = x.head_record(f, f0, keep, check=True)
    assert r["e1_ov"] < 1e-12 and r["e1_qk"] < 1e-12 and r["e1_pair_trace"] < 1e-12
    assert r["pairs_off"] == x.PAIRS and r["dirs_off"] == 48
    driven = x.head_record(f0, f0, keep, check=True)           # unchanged where decay alone would have shrunk it
    assert driven["pairs_off"] == 0 and driven["dirs_off"] == 0 and driven["e1_ov"] > 0.0
    # where decay has not yet halved an undriven product the rule cannot say anything: everything counts as off
    assert x.head_record(f0, f0, 1.0)["pairs_off"] == x.PAIRS


def test_head_factors_slice_query_key_value_and_dense_by_head():
    nh, dh, d = 2, 64, 128
    qkv = np.arange(3 * nh * dh * d, dtype=float).reshape(3 * nh * dh, d)
    dense = np.arange(d * d, dtype=float).reshape(d, d)
    bias = np.arange(3 * nh * dh, dtype=float)
    gamma = np.full(d, 2.0)
    f = x.head_factors(qkv, bias, dense, gamma, nh, 1)
    assert np.array_equal(f["Q"], qkv[3 * dh:4 * dh]) and np.array_equal(f["V"], qkv[5 * dh:6 * dh])
    assert np.array_equal(f["O"], dense[:, dh:]) and np.array_equal(f["Vg"], 2 * f["V"])
    assert np.array_equal(f["bK"], bias[4 * dh:5 * dh])


def test_tau1_matches_the_ramp_and_the_floor():
    assert x.tau1(0, 1e-3) == 0.0
    assert x.tau1(3, 1e-3) == pytest.approx(1e-3 * (0 + 1 + 2) / x.W)
    late = x.tau1(x.T + x.W, 1e-3) - x.tau1(x.T + x.W - 1, 1e-3)
    assert late == pytest.approx(1e-4)


def test_first_over_and_members_contrast():
    assert x.first_over([(1, 0.0), (2, 0.2), (4, 0.6)], 0.1) == 2
    assert x.first_over([(1, 0.0)], 0.1) is None
    L, nh = 13, 16
    a = np.zeros(L * nh)
    b = np.zeros(L * nh)
    for l, h in x.MEMBERS:
        b[l * nh + h] = 5.0
    r = x.members_contrast(a, b, L, nh, n_sets=200)
    assert r["members"] == 5.0 and r["random_median"] == 0.0 and r["p_two_sided"] < 0.05
    flat = x.members_contrast(a, a, L, nh, n_sets=200)
    assert flat["p_two_sided"] == 1.0


def test_rel_to_conserved_is_zero_under_exact_decay_and_scales_by_psi0():
    rng = np.random.default_rng(4)
    A0, B0 = rng.standard_normal((8, 40)), 0.1 * rng.standard_normal((8, 40))
    keep = 0.8
    k = math.sqrt(keep)
    r = x.rel_to_conserved(k * A0, k * B0, A0, B0, keep)
    assert r["rel"] < 1e-12 and r["scale_over_init"] == pytest.approx(keep)
    # doubling both factors with no decay: Ψ_t = 4 Ψ_0, so rel = 3
    assert x.rel_to_conserved(2 * A0, 2 * B0, A0, B0, 1.0)["rel"] == pytest.approx(3.0)


def test_an_interrupted_run_is_not_read():
    x.check_complete({"steps": {"0": 1, "256": 1}}, [0, 256], "m.json")
    with pytest.raises(x.TsError, match="1 checkpoint"):
        x.check_complete({"steps": {"0": 1}}, [0, 256], "m.json")
