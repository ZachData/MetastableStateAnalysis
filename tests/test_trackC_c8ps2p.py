"""C8′ (s2′) (`design-C8ps2p.md`): κ, τ, the labels and the rules' order, on planted logs."""
import math

import pytest

from trackC_writeup import c8ps2p as sp

pytestmark = pytest.mark.pure


def test_windows():
    assert sp.W_IN == ((262, 272), (294, 304))
    assert sp.w_after(sp.EARLY) == (273, 288) and sp.w_after(sp.LATE) == (305, 320)
    assert sp.w_spike(sp.EARLY) == (257, 261)


def test_kappa_closed_form_and_refusals():
    a = {t: 2.0 for t in range(250, 330)}
    b = {t: 4.0 for t in range(250, 330)}
    assert math.isclose(sp.kappa(a, b, (262, 272)), math.log(0.5))
    a[265] = 0.0
    with pytest.raises(sp.C8ps2pRefused):
        sp.kappa(a, b, (262, 272))
    del b[270]
    with pytest.raises(sp.C8ps2pRefused):
        sp.kappa({t: 1.0 for t in range(250, 330)}, b, (262, 272))


def test_tau_and_label():
    assert sp.tau_of(0.01) == sp.TAU_FLOOR and sp.tau_of(0.2) == 0.4
    t = sp.TAU_FLOOR
    assert sp.label(-t - 1e-9, t) == sp.CALM and sp.label(-t, t) == sp.LEVEL    # strict
    assert sp.label(t + 1e-9, t) == sp.LOUDER and sp.label(0.0, t) == sp.LEVEL


def test_r_calm_order():
    assert sp.r_calm(True, 10, 0) == sp.EVERY
    assert sp.r_calm(True, 9, 1) == sp.MOST and sp.r_calm(True, 8, 0) == sp.MOST
    assert sp.r_calm(True, 10, 2) == sp.BOTH and sp.r_calm(True, 8, 5) == sp.BOTH
    assert sp.r_calm(True, 7, 0) == sp.NOT_REP
    assert sp.r_calm(False, 10, 0) == sp.CHECK_FAILED


def test_r_dose():
    assert sp.r_dose(True, [-0.1, -0.3, -0.5, -0.8], 0.05) == sp.GROWS
    assert sp.r_dose(True, [-0.1, -0.3, -0.3, -0.8], 0.05) == sp.NOT_SHOWN        # ties are not strict
    assert sp.r_dose(True, [-0.10, -0.12, -0.14, -0.16], 0.05) == sp.NOT_SHOWN    # drop under 2b
    assert sp.r_dose(False, [-0.1, -0.3, -0.5, -0.8], 0.05) == sp.CHECK_FAILED


def test_lr_ok():
    log = {t: {"lr": 1e-3 * (1.58 if 257 <= t <= 272 else 1.0)} for t in range(257, 321)}
    assert sp.lr_ok(log, 1.58, sp.EARLY)
    assert not sp.lr_ok(log, 1.58, sp.LATE)
    del log[300]
    assert not sp.lr_ok(log, 1.58, sp.EARLY)


def _planted(g_arm_early, g_arm_late):
    """Every run's log: twins g = 1, arms g as given inside W_in, 1 elsewhere; lr per recipe."""
    logs = {}
    for n, (_, _, f, w) in sp.RUNS.items():
        rows = {}
        for t in range(257, 321):
            lr = 1e-3 * (f if w is not None and w[0] <= t <= w[1] else 1.0)
            g = 1.0
            if w == sp.EARLY and 262 <= t <= 272:
                g = g_arm_early
            if w == sp.LATE and 294 <= t <= 304:
                g = g_arm_late
            rows[t] = {"step": t, "lr": lr, "grad_norm": g, "loss": 4.0}
        logs[n] = rows
    return logs


def test_pipeline_planted_effect_and_null():
    # planted effect: every early arm (and its re-runs) at half the twin's g in W_in, late level
    logs = _planted(0.5, 1.0)
    cal = sp.calibrate_body(logs)
    assert cal["b"] == 0.0 and cal["tau"] == sp.TAU_FLOOR and cal["positive"]["pass"]
    res = sp.read_body(logs, cal)
    assert res["pass"] and res["n_E"] == 10 and res["n_L"] == 0 and res["R_calm"] == sp.EVERY
    assert res["R_dose"] == sp.NOT_SHOWN                     # equal κ across doses is not a strict order
    # planted null: nothing differs, so the positive control fails and the read is descriptive
    logs0 = _planted(1.0, 1.0)
    cal0 = sp.calibrate_body(logs0)
    assert not cal0["positive"]["pass"]
    res0 = sp.read_body(logs0, cal0)
    assert res0["R_calm"] == sp.CHECK_FAILED and res0["n_E"] == 0


RERUNS = ("BK2", "BK_3b", "s2T", "BKD", "BKM_3b", "s2E", "BKL_u1", "BKLd170_3b")


def test_pipeline_through_the_calibration_record(tmp_path):
    """CodeRabbit on #473: the planted pipeline through `write_calibration` and back, with re-runs that
    part by a little (as real ones do); identical re-runs are refused by the writer."""
    import json
    from core.records import RecordRefused
    logs = _planted(0.5, 1.0)
    with pytest.raises(RecordRefused):
        sp.write_calibration(tmp_path, logs, {})            # zero spread: b = 0 is not a measured bar
    for k, n in enumerate(RERUNS):
        for t in range(262, 305):
            logs[n][t]["grad_norm"] *= 1.0 + 0.01 * (k + 1)
    body = sp.write_calibration(tmp_path, logs, {"x": "abc"})
    cal = json.loads((tmp_path / "calibration.json").read_text())
    assert cal["b"] == body["b"] == pytest.approx(math.log(1.08)) and cal["inputs"] == {"x": "abc"}
    assert cal["positive"]["pass"]                           # s2E at 0.5 × 1.06 against s2T at 1.03
    res = sp.read_body(logs, cal)
    assert res["pass"] and res["R_calm"] == sp.EVERY and set(res["dose_by_order"]) == {"1", "R", "3"}
    assert [x[0] for x in res["dose_by_order"]["3"]] == list(sp.DOSE_3)


def test_pipeline_start_check():
    logs = _planted(0.5, 1.0)
    logs["BKR"][257]["grad_norm"] = 1.01                      # not the twin's gradient at the shared start
    res = sp.read_body(logs, sp.calibrate_body(logs))
    assert not res["checks"]["start257"] and res["R_calm"] == sp.CHECK_FAILED
