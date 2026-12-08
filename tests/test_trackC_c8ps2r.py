"""C8′ (s2⁵) (`design-C8ps3.md` "(s2⁵)"): η₋ in closed form and `main` end to end, on planted tridiagonals."""
import json

import pytest

from trackC_writeup import c8ps2q as q
from trackC_writeup import c8ps2r as r
from tests.test_trackC_c8ps2q import _rows, _tri

pytestmark = pytest.mark.pure


def test_eta_closed_form():
    al, be = _tri([-0.5, -0.07, 0.0001, 0.2, 10.0])          # equal weights 1/5
    assert r.eta_neg(al, be) == pytest.approx(0.57 / (0.57 + 10.2001))
    al, be = _tri([-1.0, -1e-6, 1e-6, 1.0])                   # Ritz values near 0 add near 0
    assert r.eta_neg(al, be) == pytest.approx(0.5, abs=1e-5)


def test_main_writes_the_record(tmp_path):
    rows = _rows(0.48)                                        # arms' most negative value smaller
    seed0 = [x for k, x in rows.items() if k[2] == 0]
    rest = [x for k, x in rows.items() if k[2] != 0]
    (tmp_path / "slq.jsonl").write_text("".join(json.dumps(x) + "\n" for x in seed0))
    (tmp_path / "slq_probes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rest))
    assert r.main(["read", "--slq", str(tmp_path), "--out", str(tmp_path)]) == 0
    rec = json.loads((tmp_path / "eta_reading.json").read_text())
    assert all(v == q.BELOW for v in rec["pairs"].values()) and "_populated" in rec
