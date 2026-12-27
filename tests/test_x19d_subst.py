"""trackC_writeup/x19d_subst.py: the five readouts' rules on arrays with known answers (the pass itself: `test_x19d_subst_smoke.py`)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trackC_writeup import x19d_subst as s  # noqa: E402

pytestmark = pytest.mark.pure


def test_write_coeff_recovers_a_planted_multiple_of_the_context_mean():
    rng = np.random.default_rng(0)
    h = rng.standard_normal((20, 8))
    mu = s.context_mean(h)
    assert mu[0] == pytest.approx(h[0]) and mu[4] == pytest.approx(h[:5].mean(0))
    assert s.write_coeff(-0.3 * mu, h) == pytest.approx(-0.3)
    assert s.write_coeff(np.zeros_like(h), h) == 0.0


def test_break_depth_sums_falls_only():
    assert s.break_depth([1.0, 0.5, 0.75, 0.75, 0.6]) == pytest.approx(0.5 + 0.2)


@pytest.mark.parametrize("d,dr,want", [
    (0.9, 0.0, "no difference larger than the bar"),
    (-1.0, 5.0, "no difference larger than the bar"),
    (2.0, None, "differs; no sham"),
    (1.5, 0.9, "differs, not separated from the sham"),
    (3.0, 2.5, "differs, as the rotated constraint does"),
    (3.0, 0.5, "differs, beyond the rotated constraint"),
    (-3.0, 3.0, "differs, beyond the rotated constraint"),
    (2.0, 4.0, "differs, less than the rotated constraint"),
])
def test_label(d, dr, want):
    assert s.label(d, dr, 1.0) == want


def test_blind_names_the_q_no_planted_edit_moves_past_its_bar():
    moves = {"one": {**dict.fromkeys(s.QS, 0.0), "attn": 1.5, "part": -1.5}}
    assert s.blind(moves, dict.fromkeys(s.QS, 1.0)) == ["mlp", "brk", "rank"]
    assert s.blind(moves, dict.fromkeys(s.QS, 2.0)) == list(s.QS)


def test_beyond_edit_tells_kept_restored_and_beyond_apart():
    assert s.beyond_edit(0.55, 0.5, 0.1).startswith("as the edit alone")
    assert s.beyond_edit(0.05, 0.5, 0.1).startswith("restored")
    assert s.beyond_edit(1.5, 0.5, 0.1) == "beyond the edit alone"
    assert s.beyond_edit(-0.5, 0.5, 0.1) == "beyond the edit alone"
    # the windows overlap when |static| < 2 bar (the gate's own numbers: S 0.023, B 0.019): neither word may win
    assert s.beyond_edit(0.005, 0.023, 0.0186).startswith("not separable")
    assert s.beyond_edit(0.002, 0.023, 0.0186).startswith("restored")
    assert s.beyond_edit(0.035, 0.023, 0.0186).startswith("as the edit alone")


def _released(vals):
    st = {f"seed{k}.{s.PRIMARY}": {"q": dict.fromkeys(s.QS, v)} for k, v in enumerate(vals)}
    st[f"static_Pi.{s.PRIMARY}"] = {"q": dict.fromkeys(s.QS, vals[0] + 2.0)}
    st[f"static_PiR.{s.PRIMARY}"] = {"q": dict.fromkeys(s.QS, vals[0])}
    return st


def test_reading_uses_the_actual_bar_and_the_frozen_h4_and_r0_words():
    rel = _released([0.0] + [1.0] * 9)                                   # seeds' range 1
    gate_out = {"planted_moves": {"one": dict.fromkeys(s.QS, 1.5)}, "edit_moves": ["attn"]}
    row = lambda v: {"q": dict.fromkeys(s.QS, v)}                        # noqa: E731
    arms = {"A0": row(0.0), "Pi": row(2.0), "PiR": row(0.0)}
    out = s.reading(rel, arms, gate_out)
    assert out["mlp"]["label"] == "differs, beyond the rotated constraint"
    assert out["attn"]["edit_alone_moves_it"].startswith("as the edit alone")
    assert "edit_alone_moves_it" not in out["mlp"]
    # a gap wider than every planted move makes the q blind at read time
    blind = s.reading(rel, {**arms, "A0": row(1.8)}, gate_out)
    assert blind["mlp"]["label"] == "not read (bar blind)"
    assert blind["attn"]["label"] == "not read (bar blind)" and "edit_alone_moves_it" not in blind["attn"]   # G4
    assert s.reading(rel, arms, gate_out, h4_pass=False)["mlp"]["label"].startswith("description only")
    assert "R0" in s.reading(rel, arms, gate_out, sham_keeps_the_sign=False)["mlp"]["label"]


def test_reading_needs_a0_and_pi():
    assert "nothing is read" in s.reading({}, {"A0": None, "Pi": None, "PiR": None}, {})["label"]


def test_read_writes_a_reading_when_an_arm_is_lost(tmp_path, monkeypatch):
    """The frozen rule's lost cases must reach disk: a reading of words only, or with no sham (/code-review on #495)."""
    import json
    from core.records import write_record
    rel = _released([0.0] + [1.0] * 9)
    gate_out = {"planted_moves": {"one": dict.fromkeys(s.QS, 1.5)}, "edit_moves": []}
    row = lambda v: {"q": dict.fromkeys(s.QS, v)}                        # noqa: E731
    for arms in ({"A0": row(0.0), "Pi": row(2.0), "PiR": None}, {"A0": row(0.0), "Pi": None, "PiR": row(0.0)}):
        out = {"q": s.reading(rel, arms, gate_out),
               "released_at_primary": [rel[f"seed{k}.{s.PRIMARY}"]["q"] for k in s.SEEDS]}
        p = tmp_path / "reading.json"
        write_record(p, out, require=["released_at_primary"])
        assert json.loads(p.read_text())["q"]
        p.unlink()
    assert s.reading(rel, {"A0": row(0.0), "Pi": row(2.0), "PiR": None}, gate_out)["mlp"]["d_pir"] == "no sham"


def test_read_with_a0_lost_needs_no_training_reading(tmp_path, monkeypatch):
    """x19d160's read refuses without A0 and writes nothing, so this one must not ask for its file (CodeRabbit, #495)."""
    import json
    import types
    from trackC_writeup import x19d160 as xd
    rel = _released([0.0] + [1.0] * 9)
    monkeypatch.setattr(s, "ROOT", tmp_path)
    monkeypatch.setattr(s, "require_gate", lambda: {"inputs": "x", "planted_moves": {}, "edit_moves": []})
    monkeypatch.setattr(s, "_open", lambda path, sha: {"states": rel})
    monkeypatch.setattr(xd, "ROOT", tmp_path / "none")
    monkeypatch.setattr(xd, "lost_arms", lambda dropped: {"A0": "refused from update 1: non-finite"})
    assert s.read(types.SimpleNamespace(without=None)) == 0
    out = json.loads((tmp_path / "reading.json").read_text())
    assert out["q"]["label"].startswith("nothing is read") and out["h4_pass"] is None
