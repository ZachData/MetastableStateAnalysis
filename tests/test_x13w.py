"""trackC_writeup/x13w.py (`design-X13w.md`): the shares, the writers' rule and the labels. No weights."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trackC_writeup import x13w as w  # noqa: E402

pytestmark = pytest.mark.pure


def test_shares_sum_to_one_and_split_the_mean():
    rng = np.random.default_rng(0)
    means = {k: rng.standard_normal(16) for k in w.components(4)}
    means["m1"] = means["m1"] + 100.0
    c = w.shares(means, 4)
    assert sum(c.values()) == pytest.approx(1.0) and set(c) == {"e", "a0", "m0", "a1", "m1", "a2", "m2", "a3", "m3"}
    assert w.writers(c) == ["m1"]


def test_writers_takes_the_fewest_in_order_of_share():
    assert w.writers({"a": 0.5, "b": 0.35, "c": 0.3, "d": -0.15}) == ["a", "b"]
    assert w.writers({"a": 0.9, "b": 0.1}) == ["a"]
    with pytest.raises(w.X13wError):
        w.writers({"a": 0.3, "b": 0.2})


def test_label_words():
    assert w.label((3,), (), (), ()) == "the break needs it"
    assert w.label((3,), (3, 4), (), ()) == "the break stays"
    assert w.label((3, 4), (4,), (), ()) == "partly"
    assert w.label((3,), (), (), (4,)).startswith("uninterpretable")
    assert w.label((), (), (), ()) == "no break to read"


def test_read_writes_the_reading_from_a_small_record(tmp_path):
    """`read` must reach disk: its labels are words, so the writer's numeric field is not them (/code-review on #495)."""
    import json
    from trackA_force.a1a import V1
    rising, broken = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], [0.1, 0.2, 0.3, 0.4, 0.2, 0.6, 0.7]
    cell = lambda e: {"centred": [], "in_var": {"3": 1.0}, "loss": 2.0, "e1c": {p: e for p in V1}}       # noqa: E731
    attr = {f"{a}.{n}": {"in_var": {"3": 1.0}, "loss": 2.0, "sum_err": 0.0, "shares": {"3": {"e": 0.6, "m0": 0.4}},
                         "norm2": {"e": 1.0}} for a, n in w.ATTR}
    knock = {}
    for a, n in w.KNOCK:
        knock[f"{a}.{n}"] = {"plain": cell(broken if a == "BP" else rising), "writers": cell(rising)}
    (tmp_path / "cells.json").write_text(json.dumps({"code": w.code_sha(), "deps": w.deps(), "writers": ["m1"], "attr": attr,
                                                     "knock": knock}))
    res = w.read(tmp_path)
    assert (tmp_path / "reading.json").exists()
    assert res["labels"]["280.writers.1e-04"] == "the break needs it"
    assert res["outside"]["280.writers.1e-04"] == {"BP": (3,), "BP_cut": (), "BK": (), "BK_cut": ()}
    assert res["counts"]["BP.280.plain.1e-04"] == [0, 0, 0, 7, 0, 0]
