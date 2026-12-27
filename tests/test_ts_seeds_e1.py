"""tools/ts_seeds_e1.py (`MATH_TRAINING_SYMMETRY.md` §18): the ratio, the order labels, the refusals. No weights."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import ts_seeds_e1 as e  # noqa: E402

pytestmark = pytest.mark.pure


def test_moved_is_zero_under_pure_decay_and_one_when_the_quantity_is_gone():
    P0 = np.diag([3.0, -1.0])
    assert e.moved(0.5 * P0, P0, 0.5) == pytest.approx(0.0)
    assert e.moved(0 * P0, P0, 0.5) == pytest.approx(1.0)


def test_head_row_reads_the_two_kinds_and_the_toy_rule_holds():
    rng = np.random.default_rng(0)
    f0 = {"Q": rng.standard_normal((64, 32)), "K": rng.standard_normal((64, 32)), "V": rng.standard_normal((64, 32)),
          "O": rng.standard_normal((32, 64))}
    same = e.head_row(f0, f0, 1.0)
    assert set(same) == {"delta_ov", "delta_qk", "moved_ov", "moved_qk"} and max(map(abs, same.values())) < 1e-12
    f = dict(f0, V=f0["V"] * 2)
    r = e.head_row(f, f0, 1.0)
    assert r["moved_ov"] > 0 and r["moved_qk"] == pytest.approx(0.0, abs=1e-12)


def test_order_needs_nine_seeds_and_never_is_last():
    assert e.order([512] * 10, [1000] * 9 + [256])["label"] == "fraction first"
    assert e.order([1000] * 10, [1000] * 10)["label"] == "same step"
    assert e.order(["never"] * 10, [512] * 10)["label"] == "imbalance first"
    assert e.order([512] * 10, [None] * 10)["label"] == "fraction first"
    assert e.order([512] * 5 + [2000] * 5, [1000] * 10)["label"] == "depends on the seed"


def test_medians_refuses_a_missing_cell():
    rec = {"size": "x", "cells": {}}
    with pytest.raises(e.E1Error, match="no record"):
        e.medians(rec, "moved_ov")


def test_the_toy_keeps_under_gradient_descent_and_not_under_adamw():
    r = e.toy()
    assert r["pass"] and r["gd"] < e.BAR < r["adamw"]


def test_a_resume_refuses_an_init_that_changed(tmp_path, monkeypatch):
    class W:
        def __init__(self, size, seed, step):
            self.rev = "new"

    monkeypatch.setattr(e.ts, "Weights", W)
    monkeypatch.setattr(e.ts, "shape_of", lambda d: (1, 1))
    monkeypatch.setattr(e, "run_sha", lambda: "c")
    size = next(iter(e.ts.SIZES))
    (tmp_path / f"{size}.json").write_text(json.dumps(
        {"size": size, "code": "c", "init_rev": {str(e.ts.SEEDS[0]): "old"}, "cells": {}}))
    with pytest.raises(e.E1Error, match="revision"):
        e.run(tmp_path)


def test_the_resume_fingerprint_follows_the_schedule(monkeypatch):
    before = e.run_sha()
    monkeypatch.setitem(e.PEAK, "pythia-160m", e.PEAK["pythia-160m"] / 2)
    assert e.run_sha() != before
