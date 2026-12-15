"""C10 U3's frozen runner (`trackC_writeup/c10_u3_run.py`): the draws, the arm's known answers, the cores and
the reading, on synthetic frames and records (no model)."""
import numpy as np
import pytest

from trackC_writeup import c10_u3_run as r
from trackS_subspace.s2 import G2_MEMBERS, head_frame

pytestmark = pytest.mark.pure


def _frames(L=2, H=3, d=32, k=4, seed=0):
    rng = np.random.default_rng(seed)
    return [[head_frame(rng.standard_normal((d, k)), rng.standard_normal((k, d)), np.abs(rng.standard_normal(d)) + 0.5)
             for _ in range(H)] for _ in range(L)]


def test_members_are_the_four_largest_of_7d():
    assert r.members() == [(5, 2), (7, 8), (12, 5), (8, 6)]


def test_rnd_draws_layer_matched_outside_the_catalogue_and_fixed():
    from trackB_circuit.b2a import parse_head
    cat = {parse_head(m) for m in G2_MEMBERS}
    d = r.rnd_draws()
    assert len(d) == r.N_CTL and d == r.rnd_draws()
    for row in d:
        assert len(row) == 4 and len(set(row)) == 4
        assert [l for l, _ in row] == [l for l, _ in r.members()]
        assert not (set(row) & cat)
    assert len({tuple(row) for row in d}) > 30          # the draws differ


def test_arm_head_known_answers_pass_and_attractive_head_is_untouched():
    f = _frames()[0][0]
    a = r.arm_head(f)
    assert a["e2_after"] == pytest.approx(1.0, abs=1e-12) and a["imag_err"] < 1e-10 and a["resid"] < 1e-10
    assert r.arm_known_answers({(0, 0): a})["pass"]
    rng = np.random.default_rng(9)
    O = rng.standard_normal((32, 4))
    g = np.ones(32)
    fp = head_frame(O, O.T, g)                            # K = Π O Oᵀ Π: symmetric PSD, nothing to flip
    ap = r.arm_head(fp)
    assert ap["edit"] == pytest.approx(0.0, abs=1e-9) and ap["e2_before"] == pytest.approx(1.0)


def test_known_answers_refuse_a_bad_readback():
    f = _frames()[0][0]
    a = r.arm_head(f)
    bad = dict(a, e2_after=1 - 1e-6)
    assert not r.arm_known_answers({(0, 0): bad})["pass"]


def test_cores_for_subset_gain_and_controls():
    fr = _frames()
    arms = {(l, h): r.arm_head(f) for l, row in enumerate(fr) for h, f in enumerate(row)}
    which = {(1, 2)}
    cores, sz = r.cores_for(fr, arms, which, "t")
    assert len(sz["edit"]) == 1
    for l, row in enumerate(fr):
        for h, f in enumerate(row):
            want = arms[(l, h)]["Kp"] if (l, h) in which else f["K"]
            assert np.allclose(cores[l][h], want)
    gc, _ = r.cores_for(fr, arms, None, "gain")
    f = fr[0][1]
    assert np.linalg.norm(gc[0][1]) == pytest.approx(np.linalg.norm(arms[(0, 1)]["Kp"]))
    c0, s0 = r.cores_for(fr, arms, None, "ctl", step=1000, draw=0)
    c1, _ = r.cores_for(fr, arms, None, "ctl", step=1000, draw=1)
    st, _ = r.cores_for(fr, arms, None, "t")
    assert s0["edit"] == pytest.approx([a["edit"] for a in arms.values()], abs=1e-9)
    assert not np.allclose(c0[0][0], c1[0][0]) and not np.allclose(c0[0][0], st[0][0])
    again, _ = r.cores_for(fr, arms, None, "ctl", step=1000, draw=0)
    assert np.allclose(again[0][0], c0[0][0])


def test_cores_for_refuses_a_mismatched_control(monkeypatch):
    fr = _frames()
    arms = {(l, h): r.arm_head(f) for l, row in enumerate(fr) for h, f in enumerate(row)}
    arms[(0, 0)] = dict(arms[(0, 0)], edit=arms[(0, 0)]["edit"] + 0.1)
    with pytest.raises(r.U3Error, match="known answer \\(iv\\)"):
        r.cores_for(fr, arms, None, "ctl", step=1000, draw=0)


def _cfg(V, G, D=0.1):
    return {"V": V, "G": G, "D": D, "nll": {"p": 3.0}}


def _recs(t_G, tM_G, g1_V=50):
    rng = np.random.default_rng(0)
    recs = {}
    for s in r.STEPS:
        e = 1e-3 * r.STEPS.index(s)                       # the record refuses a constant series
        c = {"base": _cfg(56, 4.0, 0.0), "t": _cfg(60, t_G + e, 0.5), "g_t": _cfg(56, 3.9, 0.1),
             "t_M": _cfg(56, tM_G + e, 0.2), "g_M": _cfg(56, 4.0, 0.01)}
        for i in range(r.N_CTL + 1):
            c[f"ctl_{i}"] = _cfg(int(rng.integers(40, 70)), float(rng.uniform(3.0, 3.8)), float(rng.uniform(0.3, 0.6)))
        c[f"ctl_{r.N_CTL}"]["V"] = g1_V
        for i in range(r.N_CTL):
            c[f"rnd_{i}"] = _cfg(int(rng.integers(50, 62)), float(rng.uniform(3.6, 4.0)), float(rng.uniform(0.0, 0.3)))
        recs[s] = {"configs": c, "sizes": {"t": {"edit_sum": 50.0}, "t_M": {"edit_sum": 1.0},
                                           **{f"rnd_{i}": {"edit_sum": 1.0} for i in range(r.N_CTL)}},
                   "beside": {"ind": {}}, "done": True}
    return recs


def test_read_cells_lost_and_survives():
    recs = _recs(t_G=0.5, tM_G=1.0)
    a = r.read_cells(recs, "t", "g_t", "ctl_")
    assert a["1000"]["G"]["label"] == "lost" and a["1000"]["G"]["read"]
    m = r.read_cells(recs, "t_M", "g_M", "rnd_")
    assert m["1000"]["G"]["outcome"] == "lost"
    recs = _recs(t_G=3.5, tM_G=3.9)
    a = r.read_cells(recs, "t", "g_t", "ctl_")
    assert a["2000"]["G"]["outcome"] == "survives"
    assert a["512"]["scored"] is False and a["1000"]["scored"] is True


def test_g1_and_refusal():
    assert r.g1(_recs(0.5, 1.0, g1_V=50))["pass"]
    bad = _recs(0.5, 1.0, g1_V=0)                         # draw 40 below every control at 4 steps
    g = r.g1(bad)
    assert g["labelled"] == 4 and not g["pass"]
    cells = r.read_cells(bad, "t", "g_t", "ctl_", refused="G1")
    assert not cells["1000"]["G"]["read"] and "refused" in cells["1000"]["G"]["label"]


def test_read_writes_a_record(tmp_path):
    import json
    for s, rec in _recs(0.5, 1.0).items():
        (tmp_path / f"u3_{s}.json").write_text(json.dumps(rec))
    res = r.read(tmp_path)
    assert res["all_G_outcomes"][1000] == "lost"
    assert (tmp_path / "readings.json").exists()
    b = res["beside"]["1000"]
    assert b["nll_rise_t"] == pytest.approx(0.0) and b["nll_rise_ctl_range"] == [pytest.approx(0.0)] * 2
    assert b["D_ratio_t"][0] <= b["D_ratio_t"][1] and b["share_rnd_edit_above_M"] == 1.0


def test_run_keeps_the_arm_size_summary_under_its_own_key():
    import inspect
    src = inspect.getsource(r._run_arms)
    assert 'rec["sizes"]["t_summary"]' in src and 'rec["sizes"]["t"] =' not in src


def test_run_refuses_a_step_and_goes_on():
    import inspect
    src = inspect.getsource(r.run)
    assert "except U3Refusal" in src and "refusal(rec) is not None" in src
    rec = {"known": {}}
    with pytest.raises(r.U3Refusal):
        r._known(rec, "readback", {"pass": False}, "(v)", "x")
    assert rec["known"]["readback"] == {"pass": False}


def test_control_norm_failure_is_a_per_step_refusal():
    assert ("ctl_norms", "(iv)") in r.KNOWN
    assert r.refusal({"known": {"ctl_norms": {"pass": False}}}) == "known answer (iv) failed"


def test_a_resumed_configuration_without_its_metadata_is_not_complete():
    names = [p[0] for p in r.plan()]
    assert names[:2] == ["t", "g_t"] and len(names) == 2 + (r.N_CTL + 1) + 2 + r.N_CTL
    rec = {"sizes": {"t": {}, "ctl_0": {}}, "beside": {"ind": {"base": {}}}}
    assert r.missing_meta(rec, "t") and not r.missing_meta(rec, "ctl_0") and r.missing_meta(rec, "ctl_1")
    rec["beside"]["ind"]["t"] = {}
    assert not r.missing_meta(rec, "t")


def test_g1_passes_only_at_its_worst_case_over_unseen_cells():
    recs = _recs(0.5, 1.0, g1_V=50)
    del recs[143000]
    g = r.g1(recs)
    assert g["unseen"] == 2 and g["of"] == 8 and g["pass"] == (g["labelled"] + 2 <= r.G1_MAX)
    bad = _recs(0.5, 1.0, g1_V=0)
    del bad[143000], bad[4000]                            # 2 read steps labelled, 4 cells unseen
    g = r.g1(bad)
    assert g["pass_on_read_cells"] and not g["pass"]


def test_a_read_with_every_step_refused_still_writes(tmp_path):
    import json
    for s in r.STEPS:
        (tmp_path / f"u3_{s}.json").write_text(json.dumps(
            {"code": "x", "step": s, "configs": {}, "known": {"wiring": {"pass": False, "worst": 5e-4}}}))
    res = r.read(tmp_path)
    assert res["n_steps_refused"] == len(r.STEPS) and (tmp_path / "readings.json").exists()
    assert not res["G1"]["pass"]


def test_a_step_stopped_by_a_known_answer_is_refused_not_read(tmp_path):
    import json
    for s, rec in _recs(0.5, 1.0).items():
        if s == 143000:
            rec = {"code": "x", "step": s, "configs": {}, "known": {"arm": {"pass": True},
                                                                   "wiring": {"pass": False, "worst": 5e-4}}}
        (tmp_path / f"u3_{s}.json").write_text(json.dumps(rec))
    res = r.read(tmp_path)
    assert res["all_G_outcomes"][143000] == "refused: known answer (i) failed"
    assert res["members"]["143000"] == {"refused": "known answer (i) failed", "scored": True}
    assert len(res["all_G_values"]) == 3 and "143000" not in res["beside"]
    assert len(res["G1"]["cells"]) == 6


def test_read_refuses_an_unfinished_step(tmp_path):
    import json
    for s, rec in _recs(0.5, 1.0).items():
        if s == 4000:
            rec = {**rec, "done": False}
        (tmp_path / f"u3_{s}.json").write_text(json.dumps(rec))
    with pytest.raises(r.U3Error, match="not done"):
        r.read(tmp_path)
