"""X19e's reader on planted records: a planted turn reads its labels, a flat start does not, and it refuses to read
before registration. No real record is opened."""
import json

import numpy as np
import pytest

from trackC_writeup import x19e_read as x

pytestmark = pytest.mark.pure


def _write(root, shares_of, code="c0"):
    for seed in x.SEEDS:
        for i, s in enumerate(x.GRID):
            d = root / seed
            d.mkdir(parents=True, exist_ok=True)
            e = shares_of(seed, i)
            (d / f"step{s}.json").write_text(json.dumps({"run": seed, "step": s, "code": code, "e2": e.tolist()}))


def _turn(depth, recover):
    """Median 0.5 at step 0, falling to `depth` at tag index 20 (1100), back up by `recover` at 16000."""
    def f(seed, i):
        n = len(x.GRID)
        v = 0.5 if i == 0 else depth if i <= 20 else depth + recover * (i - 20) / (n - 1 - 20)
        return np.full((x.LAYERS, x.HEADS), v)
    return f


def test_planted_turn_holds(tmp_path):
    _write(tmp_path, _turn(0.05, 0.2))
    res = x.score(x.load(tmp_path), x.IDS)
    assert [res[i]["label"] for i in x.IDS] == ["holds", "holds", "holds"]


def test_flat_start_does_not_hold(tmp_path):
    _write(tmp_path, lambda seed, i: np.full((x.LAYERS, x.HEADS), 0.5))
    res = x.score(x.load(tmp_path), ("P-OV1", "P-OV2"))
    assert res["P-OV1"]["label"] == "does not hold" and res["P-OV2"]["label"] == "does not hold"


def test_turn_without_recovery_does_not_hold(tmp_path):
    _write(tmp_path, _turn(0.05, 0.05))
    assert x.score(x.load(tmp_path), ("P-OV3",))["P-OV3"]["label"] == "does not hold"


def test_last_layer_only_fails_every_depth(tmp_path):
    def f(seed, i):
        e = np.full((x.LAYERS, x.HEADS), 0.5)
        if i > 0:
            e[-1] = 0.0
            e[:, :6] = 0.1 if i > 10 else 0.5      # half the heads turn: the median over 144 heads
        return e
    _write(tmp_path, f)
    res = x.score(x.load(tmp_path), x.IDS)
    assert res["P-OV2"]["label"] == "does not hold"


def test_minimum_at_last_tag_refuses_recovery(tmp_path):
    _write(tmp_path, lambda seed, i: np.full((x.LAYERS, x.HEADS), 0.5 - 0.4 * i / (len(x.GRID) - 1)))
    assert x.score(x.load(tmp_path), ("P-OV3",))["P-OV3"]["label"] == "refused"


def test_two_codes_refuse(tmp_path):
    _write(tmp_path, _turn(0.05, 0.2))
    f = tmp_path / "alias" / "step0.json"
    r = json.loads(f.read_text())
    r["code"] = "other"
    f.write_text(json.dumps(r))
    with pytest.raises(x.X19eRefused):
        x.load(tmp_path)


def test_refuses_before_registration(tmp_path, monkeypatch):
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"predictions": [{"id": "P-A5"}]}))
    monkeypatch.setattr(x, "REGISTRY", reg)
    monkeypatch.setattr(x, "registered", lambda registry=reg: [])
    with pytest.raises(x.X19eRefused):
        x.read(tmp_path)

