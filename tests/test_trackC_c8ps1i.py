"""C8′ (s1′i) (`design-C8ps1i.md`): R_sw, the next arms and R_2x2, with the design's calibration on
order R's window curve (S 0.18 / 0.32 / 1.63 / 2.41 / 5.61 at 4 / 5 / 6 / 8 / 16; re-run of 6: 1.45)."""
import inspect
import math

import numpy as np
import pytest

from trackC_writeup import c8ps1i as ri
from trackC_writeup import c8ps1i_pins as pins

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

S16_R, S16_3 = 5.61, 5.00
R = {4: 0.18, 5: 0.32, 6: 1.63, "6b": 1.45, 8: 2.41, 16: 5.61}


def items(mean, n=256, sd=1.0, seed=1):
    """n integer-ish per-item S with the given mean (S is a sum of count differences)."""
    x = np.random.default_rng(seed).normal(0, sd, n)
    return (x - x.mean() + mean).tolist()


def lab(a, b, S16=S16_R, ok=True, sd=1.0):
    return ri.r_sw(ok, items(a, sd=sd), items(b, sd=sd, seed=2), S16)


def test_calibration_on_order_rs_curve():
    assert lab(R[5], R[6])["R_sw"] == ri.SWITCH
    assert lab(R[5], R["6b"])["R_sw"] == ri.SWITCH
    assert lab(R[6], R[8])["R_sw"] == ri.ON5           # past the switch
    assert lab(R[8], R[16])["R_sw"] == ri.ON5
    assert lab(R[4], R[5])["R_sw"] == ri.OFF6          # before it
    assert lab(0.5, 0.9)["R_sw"] == ri.GRADED          # a planted gentle pair at R's scale


def test_thresholds_scale_with_s16():
    r = lab(0.70, 2.0, S16=S16_3)                       # 0.70 < 0.75 on order 3
    assert r["R_sw"] == ri.SWITCH and math.isclose(r["on5_at"], 0.75) and math.isclose(r["off6_at"], 0.5)
    assert lab(0.80, 2.0, S16=S16_3)["R_sw"] == ri.ON5
    assert lab(0.10, 0.45, S16=S16_3)["R_sw"] == ri.SWITCH      # ratio 4.5 wins over "not on by 6"
    assert lab(0.30, 0.45, S16=S16_3)["R_sw"] == ri.OFF6
    assert lab(0.30, 0.70, S16=S16_3)["R_sw"] == ri.GRADED


def test_ratio_needs_the_paired_ci_above_zero():
    r = lab(0.1, 0.3, sd=6.0)                            # ratio 3 but noisy items
    assert r["ratio"] >= 2.5 and r["ci_S6_minus_S5"][0] <= 0 and r["R_sw"] == ri.OFF6


def test_null_pair_reads_not_on_by_6():
    assert lab(0.0, 0.0)["R_sw"] == ri.OFF6
    r = ri.r_sw(True, [0.0] * 50, [1.0] * 50, S16_3)       # S5 = 0 < S6: ratio ∞, a finite record
    assert r["R_sw"] == ri.SWITCH and isinstance(r["ratio"], str)
    assert ri.r_sw(True, [0.0] * 50, [0.0] * 50, S16_3)["R_sw"] == ri.OFF6


def test_failed_check_and_shapes():
    assert lab(R[5], R[6], ok=False)["R_sw"] == ri.s1.CHECK_FAILED
    assert ri.next_arms(ri.s1.CHECK_FAILED) == ()
    with pytest.raises(ri.C8ps1iRefused):
        ri.r_sw(True, [1.0, 2.0], [1.0], S16_3)


def test_next_arms_as_the_design_table():
    assert ri.next_arms(ri.SWITCH) == ("BKd158q_3", "BKd158sk_3")
    assert ri.next_arms(ri.ON5) == ("BKd158q_3",)
    assert ri.next_arms(ri.OFF6) == ("BKd158w8_3",)
    assert ri.next_arms(ri.GRADED) == ("BKd158q_3", "BKd158w8_3")
    assert set(sum(ri.NEXT.values(), ())) | {ri.W5, ri.W6, ri.W6B} == set(ri.ARMS)


def test_rerun_stats_known_answers():
    w6 = [1.0, 2.0, 0.0, 3.0]
    r = ri.rerun_stats(w6, w6, [0.0, 0.0, 0.0, 0.0])
    assert r["w6b_minus_w6"] == 0.0 and r["ci_w6b_minus_w6"] == [0.0, 0.0] and r["share_items_equal_w6"] == 1.0
    assert r["item_corr_w6"] == pytest.approx(1.0) and r["w6b_minus_sk"] == pytest.approx(1.5)
    r = ri.rerun_stats(w6, [x - 0.5 for x in w6], w6)
    assert r["w6b_minus_w6"] == pytest.approx(-0.5) and r["share_items_equal_w6"] == 0.0
    with pytest.raises(ri.C8ps1iRefused):
        ri.rerun_stats(w6, w6[:3], w6)


def test_2x2_on_order_rs_cells_is_superadditive():
    q, sk, w5, w6 = (items(m, seed=i) for i, m in enumerate((0.18, 0.78, 0.32, 1.63)))
    r = ri.r_2x2(True, q, sk, w5, w6)
    assert r["R_2x2"] == ri.SUPER and math.isclose(r["I"], 0.71, abs_tol=1e-9)
    assert math.isclose(r["main_262"], 0.60, abs_tol=1e-9) and math.isclose(r["main_261"], 0.14, abs_tol=1e-9)
    assert 0.5 < r["ln"]["sk_frac_w5_to_w6"] < 0.6          # (s2⁸): 0.55 of the way on ln S


def test_2x2_additive_and_sub():
    q, sk, w5 = items(0.2), items(0.8, seed=3), items(0.4, seed=4)
    assert ri.r_2x2(True, q, sk, w5, items(1.0, seed=5))["R_2x2"] == ri.ADD
    assert ri.r_2x2(True, q, sk, w5, items(0.2, seed=5))["R_2x2"] == ri.SUB
    assert ri.r_2x2(False, q, sk, w5, items(1.0, seed=5))["R_2x2"] == ri.s1.CHECK_FAILED
    assert "ln" not in ri.r_2x2(True, [0.0] * 256, sk, w5, items(1.0, seed=5))


def test_paired_bootstrap_shares_items():
    a = items(0.5, sd=3.0)
    b = (np.asarray(a) + 0.1).tolist()                    # same items, shifted: a tight paired CI
    ci = ri.r_sw(True, a, b, S16_3)["ci_S6_minus_S5"]
    assert math.isclose(ci[0], 0.1, abs_tol=1e-9) and math.isclose(ci[1], 0.1, abs_tol=1e-9)


def test_wiring():
    assert set(pins.S_SHA) == set(ri.ARMS)
    assert ri.P_S == ("trackC/c8p/2026-12-06-p/reading.json", "39d72f9dc72f")
    assert "window" not in ri.SAME_META and "seed_order" in ri.SAME_META and "perm_sha256" in ri.SAME_META
    assert ri.ROOTS["BKM_3"].parts[-2:] == ("n2", "BKM_3") and ri.ROOTS["BKd158w6_3"].parts[-2:] == ("s1i", "BKd158w6_3")
    src = inspect.getsource(ri.s_read)
    assert "S_BKd158_3_equals_p" in src and "_check_rec" in src
    assert "pins" not in inspect.getsource(ri.code_sha)                  # pinning moves no hash


def test_a_null_read_is_written(tmp_path):
    """Two null arms: R_sw "not on by 6" with a point CI [0, 0], and read.json is still written."""
    from core.records import write_record
    sw = ri.r_sw(True, [0.0] * 64, [0.0] * 64, S16_3)
    assert sw["R_sw"] == ri.OFF6 and sw["ci_S6_minus_S5"] == [0.0, 0.0]
    body = {"design": ri.DESIGN, "inputs": {"a": "x"}, "pass": True, "next": ["BKd158w8_3"], "sw": sw,
            "beside_logs_258_264": {"a": {"258": {"lr": 0.00158}}}}
    write_record(tmp_path / "read.json", body, require=(("sw", "ci_S6_minus_S5"),), allow_constant=ri.READ_ALLOW)
    assert (tmp_path / "read.json").exists()


def test_s_read_refuses_any_arms_pinned_reading(tmp_path, monkeypatch):
    """`s --arm A --out <B's dir>` must not overwrite B's pinned reading (CodeRabbit on #477)."""
    import hashlib
    import types
    f = tmp_path / "reading.json"
    f.write_text('{"arm": "BKd158w6_3"}')
    h = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
    monkeypatch.setattr(ri, "s_sha", lambda: {a: (h if a == "BKd158w6_3" else None) for a in ri.ARMS})
    with pytest.raises(ri.C8ps1iRefused, match="BKd158w6_3's pinned"):
        ri.s_read(types.SimpleNamespace(arm="BKd158q_3", out=str(tmp_path)))
    assert f.read_text() == '{"arm": "BKd158w6_3"}'
