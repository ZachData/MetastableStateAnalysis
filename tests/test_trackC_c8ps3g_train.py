"""C8′ (s3g) (`design-C8ps3g.md`): the foreign-state trainer's table, order, and matched-state gate."""
import json

import numpy as np
import pytest

from trackC_writeup import c4_train as ct
from trackC_writeup import c8ps3g_train as tf
from trackC_writeup import c8ps3v_train as tv

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


def test_arm_rates_are_xa_and_xa0s():
    for s in range(257, 353):
        assert tf.rate("XG_3", s) == tv.rate("XA_3", s) == (1.58 if s <= 272 else 1.0)
        assert tf.rate("XG0_3", s) == tv.rate("XA0_3", s) == 1.0
    for run, bad in (("XG_3", 256), ("XG_3", 353), ("XG0_3", 256), ("G256", 10)):
        with pytest.raises(tf.C8ps3gTrainRefused):
            tf.rate(run, bad)


def test_saves_start_until_equal_the_xa_pair_and_cover_s_states():
    assert tf.SAVES["XG_3"] == tv.SAVES["XA_3"] and tf.SAVES["XG0_3"] == tv.SAVES["XA0_3"]
    assert tf.HIGH["XG_3"] == tv.HIGH["XA_3"] == tuple(range(257, 273)) and tf.HIGH["XG0_3"] == ()
    for run in ("XG_3", "XG0_3"):
        assert set((288, 304, 320, 352)) <= set(tf.SAVES[run])
        assert (tf.START[run], tf.UNTIL[run]) == (256, 352)
    assert (tf.START["G256"], tf.UNTIL["G256"], tf.SAVES["G256"]) == (0, 256, (256,))
    assert tf.SEED_ORDER == tv.SEED_ORDER == 2 and tf.SEED_F == 4 and tf.SEED_F not in (1, 2, 3)


def test_lr_of_follows_a0s_schedule_for_the_rebuild_and_the_table_for_arms():
    for s in (1, 2, 100, 256):
        assert tf.lr_of("G256", s) == ct.lr_pythia(s - 1)
    assert tf.lr_of("G256", 1) == 0.0                       # A0's warmup starts at 0
    assert tf.lr_of("XG_3", 257) == pytest.approx(1.58e-3) and tf.lr_of("XG_3", 273) == pytest.approx(1e-3)
    assert tf.lr_of("XG0_3", 300) == pytest.approx(1e-3)
    for s in (0, 257):
        with pytest.raises(tf.C8ps3gTrainRefused):
            tf.lr_of("G256", s)


def test_f_order_is_a_foreign_bijection_of_the_first_256_blocks():
    perm = tf.f_order()
    assert len(perm) == 256 * 1024 and np.array_equal(np.sort(perm), np.arange(256 * 1024))
    blocks = [np.sort(perm[i * 1024:(i + 1) * 1024]) for i in range(256)]
    assert all(not np.array_equal(b, np.arange(i * 1024, (i + 1) * 1024)) for i, b in enumerate(blocks))
    assert np.array_equal(perm, tf.f_order())                # deterministic
    assert not np.array_equal(perm, __import__("trackC_writeup.c8pm_train", fromlist=["x"]).order(1, tf.WINDOW_F))


def test_f_hook_on_the_real_rows_if_present():
    try:
        rows = ct.open_rows(ct.ROOT)
    except Exception:
        pytest.skip("pile shard 0 not on this machine")
    if len(rows) < 256 * 1024:
        pytest.skip("pile shard 0 too short")
    perm = tf.f_order()
    h = tf.check_f_hook(rows, perm)
    assert h["bijection"] and h["identity_is_batch_of"] and h["seed_f"] == 4
    x = tf.f_batch(rows, perm, 1)
    assert x.shape == (1024, 2049) and not np.array_equal(x, ct.batch_of(rows, 0))


def _opt(vals_m, vals_v, step):
    import torch
    return {"state": {i: {"step": torch.tensor(float(step)), "exp_avg": torch.tensor(m, dtype=torch.float32),
                          "exp_avg_sq": torch.tensor(v, dtype=torch.float32)}
                      for i, (m, v) in enumerate(zip(vals_m, vals_v))}}


NAMES = ["gpt_neox.layers.0.attention.query_key_value.weight", "gpt_neox.layers.0.mlp.dense_h_to_4h.weight",
         "gpt_neox.embed_in.weight"]


def _pair(scale=1.0, step=256, mscale=1.0):
    rng = np.random.default_rng(0)
    m = [rng.normal(size=8) for _ in NAMES]
    v = [np.abs(rng.normal(size=8)) + 0.5 for _ in NAMES]
    a = _opt(m, v, 256)
    f = _opt([x * mscale for x in m], [x * scale ** 2 for x in v], step)       # √v scales by `scale`
    return f, a


def test_gate_passes_a_matched_state_and_reports_the_ratios():
    f, a = _pair(scale=1.04)
    g = tf.gate_of(f, a, NAMES, [5.9] * 12, [5.95] * 12)
    assert g["passed"] and all(g["checks"].values()) and g["steps"] == [256]
    assert g["sum_sqrt_v_ratio"] == pytest.approx(1.04) and g["group_median_sqrt_v_ratio"]["mlp"] == pytest.approx(1.04)
    assert g["beside"]["m_cosine_median_by_group"]["mlp"] == pytest.approx(1.0)


@pytest.mark.parametrize("kw,failing", [({"scale": 1.2}, "sqrt_v_ratio"), ({"scale": 0.8}, "sqrt_v_ratio"),
                                        ({"step": 255}, "step_256")])
def test_gate_refuses_the_unmatched(kw, failing):
    f, a = _pair(**kw)
    g = tf.gate_of(f, a, NAMES, [5.9] * 12, [5.9] * 12)
    assert not g["passed"] and not g["checks"][failing]


def test_gate_refuses_on_loss_nonfinite_and_a_group_out_of_band():
    f, a = _pair()
    assert not tf.gate_of(f, a, NAMES, [6.2] * 12, [5.9] * 12)["checks"]["loss"]
    import torch
    f["state"][0]["exp_avg"][0] = float("nan")
    assert not tf.gate_of(f, a, NAMES, [5.9] * 12, [5.9] * 12)["checks"]["finite"]
    f2, a2 = _pair()
    f2["state"][1]["exp_avg_sq"] = f2["state"][1]["exp_avg_sq"] * 2.0 ** 2            # the MLP's √v doubles
    g = tf.gate_of(f2, a2, NAMES, [5.9] * 12, [5.9] * 12)
    assert not g["checks"]["group_ratios"]
    with pytest.raises(tf.C8ps3gTrainRefused):
        tf.gate_of({"state": {}}, a2, NAMES, [1.0], [1.0])


def test_arms_refuse_without_a_passing_gate_and_use_both_guards(tmp_path):
    import inspect
    src = inspect.getsource(tf._start_state)
    assert "gate.json" in src and "tv.check_swap(" in src and "state256.pt" in src
    tsrc = inspect.getsource(tf.train)
    assert "tl.repair_tail(" in tsrc and "tl.check_resume(" in tsrc and "tl.resume_body(" in tsrc
    assert 'd / "state256.pt"' in tsrc and "c8_trainlog" in tf.codes()
    import torch
    from trackC_writeup import c8_causal as cc8
    (tmp_path / "G256").mkdir()
    (tmp_path / "G256" / "done.json").write_text(json.dumps({}))
    torch.save({"step": 256, "arm": "G256", "opt": {}}, tmp_path / "G256" / "state256.pt")
    orig = cc8._init_state
    cc8._init_state = lambda *a, **k: (object(), object(), 256)       # the weights' own load is not what is tested
    try:
        with pytest.raises(tf.C8ps3gTrainRefused, match="gate"):                   # state present, no gate.json: refused before any swap
            tf._start_state("XG_3", "cpu", tmp_path)
        (tmp_path / "G256" / "gate.json").write_text(json.dumps({"passed": False}))
        with pytest.raises(tf.C8ps3gTrainRefused, match="gate"):                   # a failed gate: refused
            tf._start_state("XG_3", "cpu", tmp_path)
    finally:
        cc8._init_state = orig


def test_group_labels_follow_the_optimisers_names_and_keep_layernorm_out_of_attention():
    names = ["gpt_neox.layers.0.attention.query_key_value.weight", "gpt_neox.layers.0.post_attention_layernorm.weight",
             "gpt_neox.layers.0.mlp.dense_h_to_4h.weight", "gpt_neox.layers.0.input_layernorm.weight"]
    assert [tf._group(i, names) for i in range(4)] == ["attn", "other", "mlp", "other"]


def test_the_second_state_has_its_own_order_root_and_runs():
    from trackC_writeup import c8ps3f_train as t1
    assert tf.SEED_F == 4 != t1.SEED_F and tf.ROOT != t1.ROOT and not set(tf.RUNS) & set(t1.RUNS)
    assert not (tf.f_order() == t1.f_order()).all()
