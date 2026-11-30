"""C8′'s rules (`trackC_writeup/c8p_rules.py`): pure, no torch."""
import pytest

from trackC_writeup import c8p_rules as r

pytestmark = pytest.mark.deps  # the rules import trackA_force.a1a for REPO; c8p imports numpy


def test_late_rate_is_the_overshoot_only_on_289_304():
    assert r.late_rate_factor(257) == 1.0
    assert r.late_rate_factor(288) == 1.0
    assert r.late_rate_factor(289) == r.C_LATE
    assert r.late_rate_factor(304) == r.C_LATE
    assert r.late_rate_factor(305) == 1.0
    with pytest.raises(r.C8pRuleRefused):
        r.late_rate_factor(256)


def test_h_late_needs_the_gap_over_the_noise():
    assert r.h_late(0.05, 0.03, 0.001)["pass"]
    assert not r.h_late(0.0305, 0.03, 0.001)["pass"]


def test_r_late_labels():
    t, n = {"a": True, "b": True}, {"a": False, "b": False}
    assert r.r_late(t, {"a": 312, "b": 320}, True).startswith("not early")
    assert r.r_late(n, {"a": None, "b": None}, True).startswith("early")
    assert r.r_late({"a": True, "b": False}, {"a": 312, "b": None}, True).startswith("mixed")
    assert r.r_late(t, {"a": 312, "b": 320}, False) == "refused"
    assert r.r_late(t, {"a": 288, "b": 320}, True).startswith("refused: an onset")


def test_empty_gate_refuses():
    with pytest.raises(r.C8pRuleRefused):
        r.r_late({}, {}, True)
    with pytest.raises(r.C8pRuleRefused):
        r.arm_label({})


def test_theta_is_u4s_midpoint():
    assert r.U4_TRANSIENT_MAX < r.THETA < r.U4_CONTROL_MIN
    assert abs(r.THETA - 0.64844) < 1e-5


def test_r_depth():
    labels = {"a": "transient", "b": "transient", "c": "none", "d": "none", "e": "transient", "f": None}
    ku = {"a": 0.2, "b": 0.5, "c": 0.9, "d": 1.2, "e": 0.1, "f": 0.4}
    assert r.r_depth(labels, ku)["R_depth"] == "holds"
    assert r.r_depth(labels, ku)["left_out"] == ["f"]
    assert r.r_depth(labels, {**ku, "c": 0.6})["R_depth"] == "does not hold"
    assert r.r_depth({"a": "transient", "b": None}, ku)["R_depth"] == "refused"


def test_ku_min_refuses_a_missing_state():
    assert r.ku_min({1: 0.5, 2: 0.3}, [1, 2]) == {"KU_min": 0.3, "at": 2}
    with pytest.raises(r.C8pRuleRefused):
        r.ku_min({1: 0.5}, [1, 2])


def test_registration_needs_a_committed_entry(tmp_path):
    from trackC_writeup import c8p
    reg = tmp_path / "registry.json"
    reg.write_text('{"predictions": [{"id": "P-X"}]}')
    e = tmp_path / "e.json"
    assert c8p.registration(e, reg, check_git=False) == "pending"
    e.write_text('{"depth": "declined"}')
    assert c8p.registration(e, reg, check_git=False) == "declined"
    e.write_text('{"depth": "P-X"}')
    assert c8p.registration(e, reg, check_git=False) == "registered as P-X"
    e.write_text('{"depth": "P-Y"}')
    assert c8p.registration(e, reg, check_git=False) == "pending"
