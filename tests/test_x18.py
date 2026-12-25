"""X18 (`trackC_writeup/x18.py`): A3's locator re-applied to planted rows, and the page rows' handling of a missing
band (no records needed)."""
import numpy as np
import pytest

from trackC_writeup import x18

pytestmark = pytest.mark.pure


def _row(series, direction, sigma=0.01, by=None):
    r = {"series": list(series), "dir": direction, "sigma": sigma}
    if by:
        r["located_by"] = by
    return r


def test_relocate_half_point_up_and_down():
    up = np.r_[np.zeros(9), np.ones(9)]                       # steps 0..256 at 0, 512 on at 1
    assert x18.relocate(_row(up, "up")) == 512
    down = 1 - up
    assert x18.relocate(_row(down, "down")) == 512
    late = np.r_[np.zeros(10), 0.4, np.ones(7)]                # 1000 at 0.4 of the way, 2000 on
    assert x18.relocate(_row(late, "up")) == 2000


def test_relocate_turn_and_d4a():
    turn = np.r_[np.linspace(3, 1, 8), np.linspace(1.5, 5, 10)]  # minimum at index 7 (step 128)
    assert x18.relocate(_row(turn, "turn")) == 128
    v = np.r_[np.zeros(8), 19, 56, 56, 61, 57, 59, 64, 76, 72, 70]   # A3's E1 series shape
    assert x18.relocate(_row(v, "up", by="design-A5 D4 (a)")) == 512


def test_relocate_refuses_below_floor():
    tiny = np.r_[np.zeros(9), np.full(9, 1e-3)]
    assert x18.relocate(_row(tiny, "up", sigma=1.0)) is None


def test_page_rows_lists_a_missing_band_without_drawing_it(monkeypatch, tmp_path):
    import json
    a3 = {"rows": {rid: {"series": list(range(18))} for rid, g, *_ in x18.LANES if g == "located"}}
    p = tmp_path / "a3.json"
    p.write_text(json.dumps(a3))
    monkeypatch.setattr(x18, "A3_ROWS", p)
    t = {"K1": {"steps": list(range(18)), "record": str(p), "sha": "x",
                "rows": {rid: {"recomputed": 4, "pass": True} for rid, g, *_ in x18.LANES if g == "located"}},
         "bands": {lid: {"status": "doc only (record missing)", "record": "/nowhere"} for lid, g, *_ in x18.LANES
                   if g == "band"}}
    out = x18.page_rows(t)
    assert len(out["lanes"]) == len(x18.LANES)
    assert all(r["group"] == "located" for r in out["rows"])
    assert [r["date"] for r in out["lanes"] if r["group"] == "band"] == ["doc only"] * 7
