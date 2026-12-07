"""C8′ (s1)'s groups and rules (`design-C8ps1.md`): partitions cover once, R_loc's order, b*."""
import numpy as np
import pytest

from trackC_writeup import c8ps1 as s1

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

TAUS = list(s1.TAUS)


def _keys():
    ks = ["gpt_neox.embed_in.weight", "gpt_neox.final_layer_norm.weight", "gpt_neox.final_layer_norm.bias",
          "embed_out.weight"]
    for b in range(6):
        p = f"gpt_neox.layers.{b}."
        ks += [p + x for x in ("input_layernorm.weight", "input_layernorm.bias", "post_attention_layernorm.weight",
                               "post_attention_layernorm.bias", "attention.query_key_value.weight",
                               "attention.query_key_value.bias", "attention.dense.weight", "attention.dense.bias",
                               "mlp.dense_h_to_4h.weight", "mlp.dense_h_to_4h.bias", "mlp.dense_4h_to_h.weight",
                               "mlp.dense_4h_to_h.bias")]
    return ks


def _shapes(ks):
    return {k: ((1536,) if "query_key_value" in k else (7,)) for k in ks}


def test_qkv_rows_split():
    qk, v = s1.qkv_rows("QK"), s1.qkv_rows("OV")
    assert len(qk) == 1024 and len(v) == 512 and not set(qk) & set(v)
    assert list(qk[:3]) == [0, 1, 2] and 63 in qk and 64 in qk and 127 in qk and 128 in v and 191 in v
    assert 192 in qk and 320 in v


def test_partitions_cover_once():
    ks = _keys()
    for p, n_groups in (("L", 7), ("M", 5)):
        sp = s1.spec(p, ks)
        assert len(sp) == n_groups
        assert sorted(s1.coverage(sp, _shapes(ks))) == sorted(ks)
    sp = s1.spec("b", ks, 3)
    assert sorted(sp) == ["LN", "MLP", "OV", "QK"]
    assert all(".layers.3." in k for g in sp.values() for k in g)
    assert len(s1.coverage(sp, _shapes(ks))) == 12


def test_union_is_everything():
    ks = _keys()
    u = s1._union(s1.spec("M", ks))
    assert all(u[k] is None or len(u[k]) == 1536 for k in ks)


def test_coverage_refuses_overlap():
    ks = _keys()
    sp = s1.spec("M", ks)
    sp["QK"]["gpt_neox.layers.0.attention.query_key_value.weight"] = None
    with pytest.raises(s1.C8ps1Refused):
        s1.coverage(sp, _shapes(ks))


def test_unplaced_refused():
    with pytest.raises(s1.C8ps1Refused):
        s1.where("gpt_neox.layers.0.attention.rotary_emb.inv_freq")


def _sh(pairs):
    return {g: {"sigma": a, "nu": b, "sigma_ci": [a - .1, a + .1], "nu_ci": [b - .1, b + .1]}
            for g, (a, b) in pairs.items()}


def test_r_loc_order():
    assert s1.r_loc(_sh({"B0": (.8, .7), "B1": (.1, .1)}), True) == s1.CONC.format("B0")
    assert s1.r_loc(_sh({"B0": (.3, .6), "B1": (.2, .7)}), True) == s1.JOINT
    assert s1.r_loc(_sh({"B0": (.3, .2), "B1": (.2, .1)}), True) == s1.SPREAD
    assert s1.r_loc(_sh({"B0": (.6, .2), "B1": (.6, .1)}), True) == s1.MIXED   # redundant copies
    assert s1.r_loc(_sh({"B0": (.8, .7), "B1": (.6, .6)}), True) == s1.JOINT   # two both: not one
    assert s1.r_loc(_sh({"B0": (.8, .7)}), False) == s1.CHECK_FAILED
    assert s1.marginal(_sh({"B0": (.45, .2), "B1": (.1, .1)})) == ["B0"]


def test_b_star_ties_lower():
    sh = _sh({f"B{i}": (s, 0.0) for i, s in enumerate((.1, .4, .4, .2, 0, 0))} | {"E": (.9, 0)})
    assert s1.b_star(sh) == 1


def test_shares_known():
    n = 100
    a = np.full(n, 4.0)
    r = s1.shares(a, {"G": np.full(n, 3.0)}, {"G": np.full(n, 1.0)})
    assert r["G"]["sigma"] == pytest.approx(0.75) and r["G"]["nu"] == pytest.approx(0.75)
    assert r["G"]["sigma_ci"] == pytest.approx([0.75, 0.75])


def test_shares_refuse_no_excess():
    with pytest.raises(s1.C8ps1Refused):
        s1.shares(np.zeros(10), {"G": np.zeros(10)}, {"G": np.zeros(10)})


def test_read_rules_planted():
    rng = np.random.default_rng(0)
    a = 5 + rng.standard_normal(256)
    S_A = {k: a for k in TAUS}
    S_in = {k: {"B0": 0.9 * a, "B1": 0.05 * a} for k in TAUS}
    S_out = {k: {"B0": 0.1 * a, "B1": 0.95 * a} for k in TAUS}
    res = s1.read_rules(S_A, S_in, S_out, True)
    assert res["R_loc"] == s1.CONC.format("B0")
    assert res["sum_sigma"][s1.BAR_TAU] == pytest.approx(0.95)
    with pytest.raises(s1.C8ps1Refused):
        s1.read_rules(S_A, S_in, S_out, True, taus=TAUS[:2])


def test_outside_vio_matches_count():
    e = [10.0, 10.5, 10.4, 11.0, 10.0, 12.0, 11.9]
    for k in TAUS:
        assert int(s1.outside_vio(e, k).sum()) == s1.count_of(e, k)
