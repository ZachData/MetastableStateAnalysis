"""B7′ unit 2's tables (`trackB_circuit/b7p_report.py`) on hand-made step records."""

import json

import pytest

pytest.importorskip("torch")

from trackB_circuit import b7p_report as br
from trackB_circuit.b7_activity import DESCRIPTIONS, B7Error

pytestmark = pytest.mark.deps  # imports b7p_sink (torch)


def _rec(desc, b7desc):
    cells = []
    for l in range(23):
        c = {"l": l, "description": desc(l), "b7_description": b7desc(l), "rows_kept_of_b7": 0.5}
        if c["description"] != DESCRIPTIONS[0]:
            c.update({"P": 0.6, "N0": 0.1, "N1": 0.55, "per_prompt": {"P": [0.6] * 7, "N0": [0.1] * 7, "joint": [10.0] * 7}})
        cells.append(c)
    return {"code": br.ba.SINK_CODE, "cells": cells, "sha256": {"x": "y"}, "sinks": {}}


def test_grid_transitions_and_counts(tmp_path):
    recs = {0: _rec(lambda l: DESCRIPTIONS[0], lambda l: DESCRIPTIONS[0]),
            8000: _rec(lambda l: DESCRIPTIONS[2] if 7 <= l <= 19 else DESCRIPTIONS[4], lambda l: DESCRIPTIONS[3])}
    g = br.grid(recs)
    assert g["empty_steps"] == [0] and g["steps"] == [8000]
    assert sorted(len(r["l"]) for r in g["rows"]) == [10, 13]
    t = br.transitions(recs)
    assert t["mid"] == {"L→R": 13, "·→·": 13} and t["all"]["L→F"] == 10 and t["all"]["·→·"] == 23
    c = {x["step"]: x for x in br.counts(recs)}
    assert c[8000]["R"] == 13 and c[8000]["F"] == 10 and c[0]["read"] == 0
    f = br.five(recs)
    assert len(f) == 13 and all(abs(x["five_P_minus_N0"] - 0.5) < 1e-12 for x in f)
    assert all(abs(x["five_joint_share"] - 5 / 7) < 1e-12 for x in f)
    for s, r in recs.items():
        (tmp_path / f"step{s}.json").write_text(json.dumps(r))
    assert br.load(tmp_path, [0, 8000])[8000]["cells"][7]["description"] == DESCRIPTIONS[2]
    with pytest.raises(B7Error):
        br.load(tmp_path, [512])


def test_l_band():
    L = DESCRIPTIONS[3]
    assert br.l_band({"description": L, "P": 0.99, "N1": 0.985}) == "sub_key"
    assert br.l_band({"description": L, "P": 0.5, "N1": 0.45}) == "diluted_frozen"
    assert br.l_band({"description": L, "P": 0.8, "N1": 0.5}) == "beyond_arms"
    assert br.l_band({"description": DESCRIPTIONS[4], "P": 0.8, "N1": 0.5}) is None


def test_r_unresolved():
    R = DESCRIPTIONS[2]
    assert br.r_unresolved({"description": R}, {"light": {"P_minus_N0": 0.05}}) is True
    assert br.r_unresolved({"description": R}, {"light": {"P_minus_N0": 0.01}}) is False
    assert br.r_unresolved({"description": R}, {"light": None}) is None
    assert br.r_unresolved({"description": R}, {"light": {"P_minus_N0": float("nan")}}) is None
    assert br.r_unresolved({"description": DESCRIPTIONS[3]}, {"light": {"P_minus_N0": 0.5}}) is None


def test_five_with_null_n1():
    """CodeRabbit on #455: a read cell whose N1 was written as null (choice 23's NaN) does not crash."""
    r = _rec(lambda l: DESCRIPTIONS[2], lambda l: DESCRIPTIONS[3])
    for c in r["cells"]:
        c["N1"] = None
    f = br.five({8000: r})
    assert len(f) == 13 and all(x["P_minus_N1"] is None and x["L_band"] is None for x in f)
