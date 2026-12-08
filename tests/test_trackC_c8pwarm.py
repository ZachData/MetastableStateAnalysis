"""C8′ (warm) (`design-C8pwarm.md`): the descriptive family and the provenance guard."""
import json

import numpy as np
import pytest

from trackC_writeup import c8pwarm as w

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


def test_family_means_and_s_warm():
    CO = {"9.61e-05": np.array([[1, 0, 0, 1], [0, 0, 1, 1], [2, 1, 0, 0]])}
    CB = {"9.61e-05": np.array([[0, 0, 0, 1], [0, 1, 0, 0], [1, 1, 0, 0]])}
    r = w.family(CO, CB, ["9.61e-05"])["9.61e-05"]
    assert np.allclose(r["BKO_mean"], [1, 1 / 3, 1 / 3, 2 / 3]) and np.allclose(r["BK_mean"], [1 / 3, 2 / 3, 0, 1 / 3])
    assert np.allclose(r["excess_mean"], [2 / 3, -1 / 3, 1 / 3, 1 / 3])
    assert r["S_warm"] == [1.0, 1.0, 1.0] and r["S_warm_cell"]["mean"] == 1.0
    assert len(r["per_offset"]) == 4 and all("p" in c for c in r["per_offset"])


def test_family_refuses_shapes():
    with pytest.raises(w.C8pwarmRefused):
        w.family({"t": np.zeros((2, 4))}, {"t": np.zeros((3, 4))}, ["t"])
    with pytest.raises(w.C8pwarmRefused):
        w.family({"t": np.zeros((2, 3))}, {"t": np.zeros((2, 3))}, ["t"])


def _fake(tmp_path, rate="lr_pythia", init=("A0", 256, "saved weights", "m"), until=384, states=w.STATES):
    root = tmp_path / "BKO"
    (root / "ckpt").mkdir(parents=True)
    (root / "meta.json").write_text(json.dumps({"rate": rate, "init": list(init)}))
    (root / "train_log.jsonl").write_text("\n".join(json.dumps({"step": s, "lr": 1e-4}) for s in range(257, until + 1)))
    for s in states:
        (root / "ckpt" / f"step{s}").mkdir()
        (root / "ckpt" / f"step{s}" / "model.safetensors").write_bytes(b"x")
    bk = tmp_path / "BK"
    bk.mkdir()
    (bk / "meta.json").write_text(json.dumps({"rate": "peak flat", "init": ["A0", 256, "saved weights", "m"]}))
    return root, bk


def test_bko_ok_guards(tmp_path, monkeypatch):
    root, bk = _fake(tmp_path)
    monkeypatch.setattr(w.op, "BK_ROOT", bk)
    assert w.bko_ok(root)["rate"] == "lr_pythia"
    for kw in ({"rate": "peak flat"}, {"init": ("A0", 256, "saved weights", "other")}, {"until": 352},
               {"states": (288, 304, 320)}):
        r, b = _fake(tmp_path / str(len(str(kw)) + len(kw)), **kw)
        monkeypatch.setattr(w.op, "BK_ROOT", b)
        with pytest.raises(w.C8pwarmRefused):
            w.bko_ok(r)


def test_states_are_the_arms_offsets():
    from trackC_writeup import c8pop_rules as rp
    assert tuple(s - 256 for s in w.STATES) == rp.OFFSETS and set(w.STATES) <= set(rp.BK_STATES)
    assert w.TAUS == tuple(rp.TAUS)
