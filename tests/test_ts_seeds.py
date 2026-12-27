"""tools/ts_seeds.py (`MATH_TRAINING_SYMMETRY.md` §17): the statistic, its planted effect and null, and the labels,
on synthetic records. No weights."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import ts_seeds as s  # noqa: E402


pytestmark = pytest.mark.pure


def _rec(values, L=4, nh=8, d=512):
    """A record whose invariant ``k`` at (seed, step) is values(seed, step, key) (L × nh)."""
    cells = {}
    for seed in s.SEEDS:
        for t in s.STEPS:
            keys = list(s.INVARIANTS) + ([] if t == 0 else [f"d{k}" for k in s.INVARIANTS])
            cells[f"{seed}.{t}"] = {"heads": {k: np.asarray(values(seed, t, k)).ravel().tolist() for k in keys}}
    return {"size": "toy", "d": d, "layers": L, "heads": nh, "cells": cells}


def _noise(seed, key):
    return np.random.default_rng([seed, int.from_bytes(key.encode(), "big")])


def test_mean_rho_is_spearman_within_the_row():
    x = np.arange(12.0).reshape(1, 2, 6)
    assert s.mean_rho(x, x ** 3) == pytest.approx(1.0)
    assert s.mean_rho(x, -x) == pytest.approx(-1.0)
    assert s.mean_rho(x, np.zeros_like(x)) == 0.0          # a constant row has no rank correlation


def test_a_level_each_layer_has_is_not_read_as_the_inits_pick():
    rng = np.random.default_rng(0)
    layer = 10.0 * np.arange(6)[None, :, None]
    x0 = layer + rng.standard_normal((10, 6, 12))
    xt = layer + rng.standard_normal((10, 6, 12))
    assert abs(s.mean_rho(x0, xt)) < 0.1 and s.perm_p(x0, xt, n=200) > 0.01


def test_a_planted_pick_at_the_bar_is_found_and_an_independent_one_is_not():
    rng = np.random.default_rng(1)
    x0 = rng.standard_normal((10, 12, 12))
    planted = 0.25 * x0 + np.sqrt(1 - 0.25 ** 2) * rng.standard_normal(x0.shape)
    assert s.mean_rho(x0, planted) > s.RHO_BAR and s.perm_p(x0, planted, n=2000) < s.P_BAR
    assert abs(s.mean_rho(x0, rng.standard_normal(x0.shape))) < s.RHO_BAR


def test_order_label_needs_nine_seeds_and_never_counts_as_last():
    assert s.order_label([(512, 1000)] * 9 + [(1000, 512)])["label"] == "OV first"
    assert s.order_label([(None, 512)] * 10)["label"] == "QK first"
    assert s.order_label([(512, 512)] * 8 + [(128, 512)] * 2)["label"] == "depends on the seed"


def test_read_order_finds_the_first_step_past_the_band():
    d = 512
    mean0, sd0 = 0.5 + 1 / (2 * d), 1 / (np.sqrt(2) * d)

    def values(seed, t, k):
        z = {"sym_ov": 0 if t < 512 else 10, "sym_qk": 0 if t < 2000 else 10}.get(k, 0)
        return np.full((4, 8), mean0 + z * sd0)

    out = s.read_order(_rec(values))
    assert out["label"] == "OV first" and set(out["t_ov"]) == {512} and set(out["t_qk"]) == {2000}


def test_gate_passes_a_surviving_init_and_refuses_a_slot_pattern_every_seed_has():
    def base(seed, k):
        return _noise(seed, k).standard_normal((4, 8))

    def good(seed, t, k):
        k0 = k[1:] if k.startswith("d") else k
        if t <= s.EFFECT_STEP:
            return base(seed, k0)
        return _noise(seed * 1000 + t, k0).standard_normal((4, 8))

    out = s.gate_size(_rec(good), None, n_perm=1100)
    assert out["pass"] and min(out["effect"].values()) == pytest.approx(1.0) and out["null_picked"] == []

    slot = np.tile(np.arange(8.0), (4, 1))                  # the same slot order in every run
    bad = s.gate_size(_rec(lambda seed, t, k: slot), None, n_perm=1100)
    assert not bad["pass"] and len(bad["null_picked"]) == len(s.INVARIANTS) * len(s.LABEL_STEPS)


def test_cube_refuses_a_missing_cell_and_a_nan():
    rec = _rec(lambda seed, t, k: np.ones((4, 8)))
    del rec["cells"]["3.512"]
    with pytest.raises(s.SeedsError, match="3.512"):
        s.cube(rec, 512, "sym_ov")
    rec = _rec(lambda seed, t, k: np.full((4, 8), np.nan))
    with pytest.raises(s.SeedsError, match="not finite"):
        s.cube(rec, 0, "sym_ov")


def test_the_part_training_added_is_one_factored_core():
    rng = np.random.default_rng(2)
    def head():                                             # noqa: E306
        return {"O": rng.standard_normal((32, 8)), "Vg": rng.standard_normal((8, 32)),
                "Q": rng.standard_normal((24, 32)), "K": rng.standard_normal((24, 32))}
    f, f0 = head(), head()
    got = s.head_invariants(f, f0)
    for kind in ("ov", "qk"):
        A, B = s.cores(f)[kind]
        A0, B0 = s.cores(f0)[kind]
        M = A @ B - A0 @ B0
        sym = (M + M.T) / 2
        sv = np.linalg.svd(M, compute_uv=False)
        assert got[f"dsym_{kind}"] == pytest.approx(np.sum(sym ** 2) / np.sum(M ** 2))
        assert got[f"dsr_{kind}"] == pytest.approx(np.sum(sv ** 2) / sv[0] ** 2)
    assert "dsym_ov" not in s.head_invariants(f, None)


def test_a_reading_with_never_and_zero_spread_is_written(tmp_path, monkeypatch):
    rec = _rec(lambda seed, t, k: np.full((4, 8), 0.5 + 1 / 1024))    # at the init's mean: never leaves, no spread
    recs = {size: dict(rec, size=size) for size in s.SIZES}
    for size, r in recs.items():
        (tmp_path / f"{size}.json").write_text("{}")
    monkeypatch.setattr(s, "records", lambda out: recs)
    monkeypatch.setattr(s, "N_PERM", 20)
    monkeypatch.setattr(s, "read_picks", lambda rec: {"sym_ov": {"at": {512: {"rho": 0.0}}}})
    (tmp_path / "gate.json").write_text(s.json.dumps({"pass": True, "code": s.code_sha(), "inputs": {
        size: s.file_sha(tmp_path / f"{size}.json") for size in s.SIZES},
        "known": s.known_shas(tmp_path.parent / "x16")}))
    out = s.read(tmp_path)["sizes"]["pythia-70m"]
    assert out["order"]["t_ov"] == ["never"] * 10 and out["shift"]["sym_ov"][0]["shift_over_sd"] == "seed sd 0"


def test_a_float_sd_of_identical_medians_reads_as_zero():
    rec = _rec(lambda seed, t, k: np.full((4, 8), 0.3 + (0.1 if t else 0.0) + 1e-18 * seed))
    assert s.read_shift(rec)["sym_ov"][0]["shift_over_sd"] == "seed sd 0"


def test_an_interrupted_run_resumes(tmp_path, monkeypatch):
    """The written record carries the writer's `_populated`; a second `run` must be able to add cells to it."""
    import json

    class Fake:
        def __init__(self, size, seed, step):
            self.rev, self.file = f"r{step}", "fake"
            self.rng = np.random.default_rng([seed, step])

        def __getitem__(self, k):
            shape = {"query_key_value.weight": (384, 128), "query_key_value.bias": (384,),
                     "attention.dense.weight": (128, 128), "input_layernorm.weight": (128,),
                     "embed_in.weight": (8, 128)}
            return self.rng.standard_normal(next(v for n, v in shape.items() if k.endswith(n)))

    monkeypatch.setattr(s, "Weights", Fake)
    monkeypatch.setattr(s, "SEEDS", (0,))
    monkeypatch.setattr(s, "SIZES", {"toy": 128})
    monkeypatch.setattr(s, "shape_of", lambda d: (1, 2))
    monkeypatch.setattr(s, "run_sha", lambda: "x")
    monkeypatch.setattr(s, "STEPS", (0, 16))
    s.run("toy", tmp_path)
    monkeypatch.setattr(s, "STEPS", (0, 16, 128))
    s.run("toy", tmp_path)
    assert set(json.loads((tmp_path / "toy.json").read_text())["cells"]) == {"0.0", "0.16", "0.128"}


def test_a_missing_known_answer_record_refuses_where_one_exists(tmp_path):
    assert s.known_record(tmp_path, "pythia-160m") is None
    with pytest.raises(s.SeedsError, match="missing"):
        s.known_record(tmp_path, "pythia-70m")


def test_the_gate_notices_a_changed_reference(tmp_path):
    a = s.known_shas(tmp_path)
    assert set(a) == set(s.SIZES) and not any(a.values())
    (tmp_path / "pythia-70m.json").write_text("{}")
    assert s.known_shas(tmp_path) != a
