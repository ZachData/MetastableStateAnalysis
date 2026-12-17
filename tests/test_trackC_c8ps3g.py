"""C8′ (s3g) (`design-C8ps3g.md`): R_g on planted values, and the reader's fixed states."""
import numpy as np
import pytest

from trackC_writeup import c8ps3g as f

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

S_E = 5.00


def _items(mean, n=256, seed=0, sd=1.0):
    x = np.random.default_rng(seed).normal(0, sd, n)
    return (x - x.mean() + mean).tolist()


@pytest.mark.parametrize("val,label", [(5.0, f.KEEPS), (0.09, f.DAMPS), (1.5, f.GRADED), (2.5, f.KEEPS),
                                       (0.5, f.DAMPS), (0.51, f.GRADED), (2.49, f.GRADED)])
def test_r_g_planted(val, label):
    r = f.r_g(True, _items(val, seed=1, sd=0.05), S_E, 0.46)
    assert r["R_g"] == label
    assert r["keeps_at"] == 2.5 and r["damps_at"] == 0.5 and abs(r["S_G"] - val) < 1e-9
    assert r["S_A"] == 0.46 and r["S_A_over_S_E"] == pytest.approx(0.092)


def test_robust_needs_both_ci_ends():
    assert f.r_g(True, _items(5.0, sd=0.3), S_E)["robust"]
    edge = f.r_g(True, _items(2.6, sd=3.0), S_E)
    assert edge["R_g"] == f.KEEPS and not edge["robust"] and f.GRADED in edge["corner_labels"]


def test_failed_check_is_descriptive_and_shape_refused():
    from trackC_writeup import c8ps1 as s1
    assert f.r_g(False, _items(5.0), S_E)["R_g"] == s1.CHECK_FAILED
    with pytest.raises(f.C8ps3gRefused):
        f.r_g(True, [], S_E)


def test_states_and_controls_are_the_xa_pairs():
    from trackC_writeup import c8ps3g_train as tf
    from trackC_writeup import c8ps3v as v
    assert f.STATES["XG_3"] == f.STATES["XG0_3"] == v.EARLY4 == (288, 304, 320, 352)
    for r in f.RUNS:
        assert set(f.STATES[r]) <= set(tf.SAVES[r])
    assert f.CONTROL == {"XG_3": "XG0_3"} and f.RECS["XG_3"] == f.RECS["XG0_3"]
    assert f.KEEPS_G == v.CARRY_F and f.DAMPS_G == v.NONE_F      # (s3v)'s bars, as the design says


def test_second_state_against_the_first_is_paired_and_agrees_only_when_not_separated():
    sF = _items(0.97, seed=1, sd=0.4)
    noise = np.random.default_rng(5).normal(0, 0.5, len(sF))
    noise = noise - noise.mean() + 0.02
    same = f.r_g(True, (np.asarray(sF) + noise).tolist(), S_E, 0.46, sF)   # a tiny, noisy paired shift: not separated
    assert same["R_g"] == f.GRADED and same["label_F"] == f.GRADED and same["agrees"]
    assert same["G_against_F"] == "not separated" and same["S_F"] == pytest.approx(0.97)
    up = f.r_g(True, [x + 0.5 for x in sF], S_E, 0.46, sF)                   # same label, but paired CI > 0
    assert up["G_against_F"] == "above" and not up["agrees"] and up["R_g"] == f.GRADED
    low = f.r_g(True, [x - 0.8 for x in sF], S_E, 0.46, sF)                  # 0.17: below the first, label "damps"
    assert low["R_g"] == f.DAMPS and low["G_against_F"] == "below" and not low["agrees"]
    assert "agrees" not in f.r_g(True, sF, S_E)                              # no pinned S_F: no comparison
    with pytest.raises(f.C8ps3gRefused):
        f.r_g(True, sF, S_E, 0.46, sF[:10])


def test_the_reader_pins_the_first_state_s_per_item_and_logs_both_arms():
    assert f.S3F_READ[0].endswith("2026-12-12-s3f/read.json")
    assert {"XF_3", "XF0_3", "XA_3", "XG_3", "XG0_3"} <= set(f.ROOTS)
    assert f.ROOTS["XG_3"] != f.ROOTS["XF_3"] and f.OUT.endswith("s3g")


def test_pinned_reads_are_checked_by_full_digest(tmp_path, monkeypatch):
    """A pinned read with the same values reordered has the same mean; only its digest refuses it (#484)."""
    import hashlib
    import json
    rel = f.S3V_READ[0]
    body = {"split": "val", "k": 3, "S": {"A": {str(f.s1.BAR_TAU): [1.0, 2.0, 3.0]}}, "R_v": {"S_A": 2.0}}
    p = tmp_path / rel
    p.parent.mkdir(parents=True)
    p.write_bytes(json.dumps(body).encode())
    monkeypatch.setattr(f.s1, "DATA", tmp_path)
    monkeypatch.setitem(f.PIN_SHA, rel, hashlib.sha256(p.read_bytes()).hexdigest())
    assert f._pinned_bytes(rel)["k"] == 3
    body["S"]["A"][str(f.s1.BAR_TAU)] = [3.0, 2.0, 1.0]
    p.write_bytes(json.dumps(body).encode())
    with pytest.raises(f.C8ps3gRefused, match="not the pinned read"):
        f._pinned_bytes(rel)
