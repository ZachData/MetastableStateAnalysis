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


THREE = ("P-OV1", "P-OV2", "P-OV3")


def _write_ind(root, top_of, code="i0"):
    """Induction records: one head (layer 5, head 1) carries `top_of(i)`, the rest 0.01."""
    for seed in x.SEEDS:
        for i, s in enumerate(x.GRID):
            d = root / seed
            d.mkdir(parents=True, exist_ok=True)
            e = np.full((x.LAYERS, x.HEADS), 0.01)
            e[5, 1] = top_of(i)
            (d / f"step{s}.json").write_text(json.dumps({"run": seed, "step": s, "code": code, "ind": e.tolist()}))


def _rise_at(k):
    """A top induction score 0.02 until tag index k, then 0.9 (its half-rise is GRID[k])."""
    return lambda i: 0.02 if i < k else 0.9


def test_planted_turn_holds(tmp_path):
    _write(tmp_path / "ov", _turn(0.05, 0.2))
    _write_ind(tmp_path / "ind", _rise_at(25))          # OV half-fall at index 1 (10), induction at 2000
    res = x.score(x.load(tmp_path / "ov"), x.IDS, x.load_ind(tmp_path / "ind"))
    assert [res[i]["label"] for i in x.IDS] == ["holds"] * 4


def test_flat_start_does_not_hold(tmp_path):
    _write(tmp_path, lambda seed, i: np.full((x.LAYERS, x.HEADS), 0.5))
    res = x.score(x.load(tmp_path), ("P-OV1", "P-OV2"))
    assert res["P-OV1"]["label"] == "does not hold" and res["P-OV2"]["label"] == "does not hold"


def test_turn_without_recovery_does_not_hold(tmp_path):
    _write(tmp_path, _turn(0.05, 0.04))                  # the fall 0.45: the bar is 0.045
    assert x.score(x.load(tmp_path), ("P-OV3",))["P-OV3"]["label"] == "does not hold"


def test_last_layer_only_fails_every_depth(tmp_path):
    def f(seed, i):
        e = np.full((x.LAYERS, x.HEADS), 0.5)
        if i > 0:
            e[-1] = 0.0
            e[:, :6] = 0.1 if i > 10 else 0.5      # half the heads turn: the median over 144 heads
        return e
    _write(tmp_path, f)
    res = x.score(x.load(tmp_path), THREE)
    assert res["P-OV2"]["label"] == "does not hold"


def test_still_falling_at_last_tag_does_not_hold(tmp_path):
    """A turn that deepens through the window is h0 ("the turn lasts"), not a refusal (/challenge-pr on #498)."""
    _write(tmp_path, lambda seed, i: np.full((x.LAYERS, x.HEADS), 0.5 - 0.4 * i / (len(x.GRID) - 1)))
    res = x.score(x.load(tmp_path), THREE)
    assert res["P-OV3"]["label"] == "does not hold" and res["P-OV3"]["seeds_holding"] == 0
    assert res["P-OV1"]["label"] == "holds"
    assert all(c["still_falling"] for c in res["seeds"].values())


def test_only_registered_cells_are_kept(tmp_path):
    _write(tmp_path, _turn(0.05, 0.2))
    res = x.score(x.load(tmp_path), ("P-OV1",))
    assert set(res) == {"seeds", "P-OV1"}
    assert all(set(c) == {"P-OV1", "start", "least", "least_at"} for c in res["seeds"].values())


def test_two_codes_refuse(tmp_path):
    _write(tmp_path, _turn(0.05, 0.2))
    f = tmp_path / "alias" / "step0.json"
    r = json.loads(f.read_text())
    r["code"] = "other"
    f.write_text(json.dumps(r))
    with pytest.raises(x.X19eRefused):
        x.load(tmp_path)


def _registry(tmp_path, *entries):
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"predictions": [{"id": "P-A5", "status": "active", "instrument": "", "superseded_by": None},
                                               *entries]}))
    return reg


def _entry(i, instrument, status="active", superseded_by=None):
    return {"id": i, "status": status, "instrument": instrument, "superseded_by": superseded_by}


def test_refuses_before_registration(tmp_path, monkeypatch):
    """Refused on the registry alone: no record is opened (load would fail the test)."""
    reg = _registry(tmp_path)
    assert x.registered(reg) == []
    monkeypatch.setattr(x, "load", lambda *a: pytest.fail("records opened before registration"))
    with pytest.raises(x.X19eRefused, match="register before reading"):
        x.read(tmp_path, registry=reg)


@pytest.mark.parametrize("least,recovery,holds", [
    (0.0, 0.05, True), (0.0, 0.3 - 0.25, True), (0.0, 0.0499, False),      # a tenth of the fall 0.5: bar 0.05
    (0.3, 0.03, True), (0.3, 0.025, False),                                # a tenth is 0.02: the floor 0.03 rules
])
def test_recovery_bar_is_a_tenth_of_the_fall_with_a_floor(tmp_path, least, recovery, holds):
    """On the bar holds up to rounding (0.3 - 0.25 is 0.04999999999999999); under it does not; a shallow fall's
    tenth is lifted to the floor (the user's 2027-01-01)."""
    def f(seed, i):
        v = 0.5 if i == 0 else least if i < len(x.GRID) - 1 else least + recovery
        return np.full((x.LAYERS, x.HEADS), v)
    _write(tmp_path, f)
    assert x.score(x.load(tmp_path), ("P-OV3",))["P-OV3"]["label"] == ("holds" if holds else "does not hold")


def test_induction_before_the_turn_does_not_hold_p_ov4(tmp_path):
    """The OV median halves at 1100 (index 20); induction's half-rise at 450 (index 12) is earlier."""
    def f(seed, i):
        v = 0.5 if i < 20 else 0.05 if i < len(x.GRID) - 1 else 0.3
        return np.full((x.LAYERS, x.HEADS), v)
    _write(tmp_path / "ov", f)
    _write_ind(tmp_path / "ind", _rise_at(12))
    res = x.score(x.load(tmp_path / "ov"), ("P-OV4",), x.load_ind(tmp_path / "ind"))
    assert res["P-OV4"]["label"] == "does not hold"
    c = res["seeds"]["alias"]
    assert (c["ov_half_at"], c["ind_half_at"]) == (1100, 450)


def test_same_tag_holds_p_ov4_and_no_turn_does_not(tmp_path):
    def f(seed, i):
        v = 0.5 if i < 20 else 0.05
        return np.full((x.LAYERS, x.HEADS), v)
    _write(tmp_path / "ov", f)
    _write_ind(tmp_path / "ind", _rise_at(20))
    assert x.score(x.load(tmp_path / "ov"), ("P-OV4",), x.load_ind(tmp_path / "ind"))["P-OV4"]["label"] == "holds"
    _write(tmp_path / "flat", lambda seed, i: np.full((x.LAYERS, x.HEADS), 0.5 if i == 0 else 0.35))
    res = x.score(x.load(tmp_path / "flat"), ("P-OV4",), x.load_ind(tmp_path / "ind"))
    assert res["P-OV4"]["label"] == "does not hold"      # P-OV1 fails: no turn to date


def test_p_ov4_refuses_without_induction_records(tmp_path):
    _write(tmp_path / "ov", _turn(0.05, 0.2))
    with pytest.raises(x.X19eRefused, match="induction"):
        x.score(x.load(tmp_path / "ov"), ("P-OV4",))
    _write_ind(tmp_path / "ind", _rise_at(25))
    f = tmp_path / "ind" / "caprica" / "step100.json"
    r = json.loads(f.read_text())
    r["code"] = "other"
    f.write_text(json.dumps(r))
    with pytest.raises(x.X19eRefused, match="codes"):
        x.load_ind(tmp_path / "ind")
    f.unlink()
    with pytest.raises(x.X19eRefused, match="no induction record"):
        x.load_ind(tmp_path / "ind")


def test_read_does_not_write_over_a_reading(tmp_path, monkeypatch):
    sha = x.code_sha()
    reg = _registry(tmp_path, _entry("P-OV1", f"x19e_read.py {sha}"))
    _write(tmp_path / "ov", _turn(0.05, 0.2))
    monkeypatch.setattr(x, "OUT", tmp_path / "out")
    x.read(tmp_path / "ov", registry=reg)
    assert json.loads((tmp_path / "out" / "reading.json").read_text())["P-OV1"]["label"] == "holds"
    with pytest.raises(x.X19eRefused, match="not written over"):
        x.read(tmp_path / "ov", registry=reg)


def test_registered_reads_active_entries_naming_the_fingerprint(tmp_path):
    sha = x.code_sha()
    reg = _registry(tmp_path, _entry("P-OV3", f"read by x19e_read.py, fingerprint {sha}"),
                    _entry("P-OV1", f"x19e_read.py {sha}"),
                    _entry("P-OV2", f"x19e_read.py {sha}", status="withdrawn"))
    assert x.registered(reg) == ["P-OV1", "P-OV3"]
    sup = _registry(tmp_path, _entry("P-OV1", f"x19e_read.py {sha}", superseded_by="P-OV1b"))
    assert x.registered(sup) == []


def test_refuses_an_entry_naming_another_fingerprint(tmp_path):
    reg = _registry(tmp_path, _entry("P-OV1", "x19e_read.py 000000000000"))
    with pytest.raises(x.X19eRefused):
        x.registered(reg)

