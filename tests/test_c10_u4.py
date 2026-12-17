"""C10 U4 (`trackC_writeup/c10_u4.py`): the mirror arm's known answers, the controls' directions and scale search,
the cores, the gate's and the cells' readings, on synthetic frames and planted records (no model)."""
import json

import numpy as np
import pytest

from tests.test_c10_u3_run import _frames
from trackC_writeup import c10_u4 as u
from trackS_subspace.s2 import head_frame, ip

pytestmark = pytest.mark.pure


def test_flip_and_mirror_known_answers():
    f = _frames()[0][0]
    t, m = u.arm_head(f, "t"), u.arm_head(f, "m")
    assert t["e2_after"] == pytest.approx(1.0, abs=1e-12) and u.arm_ok(t, "t")
    assert m["e2_after"] == pytest.approx(0.0, abs=1e-12) and u.arm_ok(m, "m")
    assert m["imag_err"] < 1e-10 and m["resid"] < 1e-10
    assert not u.arm_ok(dict(m, e2_after=1e-6), "m") and not u.arm_ok(t, "m")


def test_mirror_edits_an_attractive_head_and_the_flip_leaves_it():
    rng = np.random.default_rng(9)
    O = rng.standard_normal((32, 4))
    f = head_frame(O, O.T, np.ones(32))                   # symmetric PSD: every eigenvalue attractive
    assert u.arm_head(f, "t")["edit"] == pytest.approx(0.0, abs=1e-9)
    m = u.arm_head(f, "m")
    assert m["edit"] > 0.5 and m["e2_after"] == pytest.approx(0.0, abs=1e-12)


def test_ctl_dir_matches_the_edit_size_and_is_orthogonal_to_k_in_the_span():
    f = _frames()[0][1]
    a = u.arm_head(f, "t")
    D = u.ctl_dir(f, a["Kp"], (a["Ub"], a["Ub"]), np.random.default_rng(0))
    assert np.linalg.norm(D) == pytest.approx(np.linalg.norm(a["Kp"] - f["K"]))
    U = a["Ub"]
    Kp_ = U @ (U.T @ f["K"] @ U) @ U.T
    assert abs(ip(D, Kp_)) < 1e-9 * np.linalg.norm(D) * np.linalg.norm(Kp_)
    assert np.allclose(U @ (U.T @ D @ U) @ U.T, D)          # inside the arm's span
    D2 = u.ctl_dir(f, a["Kp"], (a["Ub"], a["Ub"]), np.random.default_rng(0))
    assert np.allclose(D, D2)


def test_layer_cores_replace_only_the_named_heads():
    base = [np.stack([np.eye(4) * (l + h + 1) for h in range(3)]) for l in range(2)]
    out = u.layer_cores(base, {(1, 2): np.zeros((4, 4))})
    assert np.allclose(out[1][2], 0) and np.allclose(out[0], base[0]) and np.allclose(out[1][:2], base[1][:2])
    assert not np.allclose(base[1][2], 0)                  # the base is not modified


@pytest.mark.parametrize("target", [0.01, 0.3, 2.0, 7.5])
def test_match_scale_finds_a_monotone_rise(target):
    m = u.match_scale(lambda c: 0.05 * c ** 2, target)
    assert m["matched"] and abs(m["rise"] - target) <= u.MATCH_TOL * target and m["evals"] <= u.MAX_EVAL


def test_match_scale_reports_an_unreachable_target():
    m = u.match_scale(lambda c: 1e-6 * c, 5.0)
    assert not m["matched"] and m["evals"] <= u.MAX_EVAL


def _cfg(G, V=56, D=0.1, nll=3.0):
    return {"G": G, "V": V, "D": D, "nll": {"p": nll}}


def _rec(arm_G, ctl_G, name="z", floor=False, matched=None, null_G=None):
    c = {"base": _cfg(8.0, D=0.0), name: _cfg(arm_G, D=0.5, nll=3.2)}
    for d, g in enumerate(ctl_G):
        c[f"{name}_ctl_{d}"] = _cfg(g, V=50 + d % 7, D=0.3 + 0.01 * d, nll=3.2)
    ok = matched if matched is not None else [True] * len(ctl_G)
    nulls = null_G if null_G is not None else [7.45, 7.5, 7.55, 7.6, 7.65]
    for j, g in enumerate(nulls):
        c[f"{name}_null_{j}"] = _cfg(g, nll=3.2)
    return {"configs": c, "known": {}, "match": {name: {"target": 0.2, "floor": floor,
                                                         "ctl": {str(d): {"matched": ok[d]} for d in range(len(ctl_G))},
                                                         "null": {str(j): {"matched": True} for j in range(len(nulls))}}}}


def test_gate_passes_a_planted_effect_and_refuses_a_null():
    ctl = list(np.linspace(7.0, 7.9, u.N_CTL))
    g = u.gate_read(_rec(3.0, ctl))
    assert g["pass"] and g["effect_label"] == "lower" and g["null_as_controls"] == u.N_NULL
    assert not u.gate_read(_rec(7.5, ctl))["pass"]         # the effect is inside its controls
    bad = u.gate_read(_rec(3.0, ctl, null_G=[6.0, 6.1, 7.5, 7.5, 7.5]))   # two null draws below every control
    assert bad["null_as_controls"] == 3 and not bad["pass"]


def test_gate_read_refuses_an_unfinished_calibration_without_a_keyerror():
    """_open_step can save the gate record with an empty match before a wiring refusal (CodeRabbit on #485 round 4)."""
    assert u.gate_read({"configs": {}, "known": {}, "match": {}})["pass"] is False
    ctl = list(np.linspace(7.0, 7.9, u.N_CTL))
    r = _rec(3.0, ctl)
    del r["configs"]["z_ctl_3"]                            # a matched control without its config
    g = u.gate_read(r)
    assert g["pass"] is False and "unfinished" in g["refused"]
    r = _rec(3.0, ctl)
    del r["configs"]["z_null_0"]                           # a matched null draw without its config
    assert u.gate_read(r)["pass"] is False


def test_the_planted_null_is_not_the_controls_against_each_other():
    """Each control against the other 19 always gives 18 of 20 (the extremes are extreme): not a test."""
    ctl = list(np.random.default_rng(0).normal(7.5, 0.2, u.N_CTL))
    from trackS_subspace.s2 import label
    assert sum(label(ctl[i], ctl[:i] + ctl[i + 1:]) == "as its controls" for i in range(u.N_CTL)) == u.N_CTL - 2
    import inspect
    assert "z_null_" in inspect.getsource(u.gate_read)


def test_read_cell_specific_only_below_every_matched_control():
    ctl = list(np.linspace(7.0, 7.9, u.N_CTL))
    c = u.read_cell(_rec(6.0, ctl, name="t_L3"), "t_L3")
    assert c["specific"] and c["G"]["outcome"] == "weakened" and c["specific_excess"] < 0
    c = u.read_cell(_rec(7.5, ctl, name="t_L3"), "t_L3")
    assert not c["specific"] and c["G"]["outcome"] == "survives"
    few = [True] * (u.MIN_MATCHED - 1) + [False] * (u.N_CTL - u.MIN_MATCHED + 1)
    assert "refused" in u.read_cell(_rec(6.0, ctl, name="t_L3", matched=few), "t_L3")


def test_read_writes_cells_and_a_skipped_step(tmp_path):
    ctl = list(np.linspace(7.0, 7.9, u.N_CTL))
    gate = _rec(3.0, ctl)
    gate["gate"] = u.gate_read(gate)
    (tmp_path / f"gate_{u.GATE_STEP}.json").write_text(json.dumps(gate))
    for i, s in enumerate(u.STEPS):
        if s == 143000:
            (tmp_path / f"u4_{s}.json").write_text(json.dumps({"skipped": "X5b's W1 did not pass", "known": {}}))
            continue
        rec = {"configs": {"base": _cfg(8.0, D=0.0)}, "known": {}, "match": {}, "done": True}
        for l in range(u.N_LAYERS):
            for k in ("t", "m"):
                r = _rec(6.0 + 0.01 * l + i if (l == 3 and k == "t") else 7.5 + 0.001 * l + 0.0001 * i, ctl, name=f"{k}_L{l}")
                rec["configs"].update({n: v for n, v in r["configs"].items() if n != "base"})
                rec["match"].update(r["match"])
        (tmp_path / f"u4_{s}.json").write_text(json.dumps(rec))
    res = u.read(tmp_path)
    assert res["steps"]["1000"]["specific"] == {"t": ["t_L3"], "m": []}
    assert res["steps"]["143000"] == {"refused": "X5b's W1 did not pass"}
    assert (tmp_path / "readings.json").exists()


def test_run_refuses_without_a_passed_gate(tmp_path):
    with pytest.raises(u.U4Error, match="calibration gate"):
        u.run(tmp_path)


def test_placed_values_are_the_frozen_tables():
    assert (u.N_CTL, u.MATCH_TOL, u.MAX_EVAL, u.MIN_MATCHED, u.DAMAGE_FLOOR, u.N_NULL, u.NULL_MIN) == (20, 0.10, 8, 15, 0.005, 5, 4)
    assert u.STEPS == (1000, 4000, 143000) and u.GATE_STEP == 1000 and u.N_LAYERS * u.N_HEADS == 384


def test_gate_read_refuses_a_calibration_stopped_before_its_last_control_match():
    """CodeRabbit on #486: a checkpoint with match keys 0..N_CTL-2 only is unfinished, not a KeyError."""
    ctl = list(np.linspace(7.0, 7.9, u.N_CTL))
    r = _rec(3.0, ctl)
    del r["match"]["z"]["ctl"][str(u.N_CTL - 1)]
    g = u.gate_read(r)
    assert g["pass"] is False and "unfinished" in g["refused"]
    r = _rec(3.0, ctl, matched=[True] * (u.N_CTL - 1) + [False])     # present but unmatched: a completed attempt
    assert u.gate_read(r)["pass"]
    r = _rec(3.0, ctl)
    del r["match"]["z"]["null"][str(u.N_NULL - 1)]                  # stopped before the last null draw (round 2)
    g = u.gate_read(r)
    assert g["pass"] is False and "unfinished" in g["refused"]
