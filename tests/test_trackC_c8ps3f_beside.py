"""C8′ (s3f) post hoc beside (`c8ps3f_beside.py`): the state comparison on planted tensors."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c8ps3f_beside as b


def _state(m, v, step=256):
    return {0: {"step": step, "exp_avg": torch.tensor(m), "exp_avg_sq": torch.tensor(v)}}


def test_identical_states_read_one():
    rng = np.random.default_rng(0)
    m, v = rng.normal(size=200), rng.uniform(1e-6, 1e-4, 200)
    r = b.compare(_state(m, v), _state(m, v), lambda i: "mlp")["mlp"]
    assert r["sqrt_v_corr"] == pytest.approx(1.0) and r["dir_cos"] == pytest.approx(1.0)
    assert r["dir_norm_ratio"] == pytest.approx(1.0) and r["n_tensors"] == 1


def test_scaled_m_keeps_direction_and_scales_norm():
    rng = np.random.default_rng(1)
    m, v = rng.normal(size=100), rng.uniform(1e-6, 1e-4, 100)
    r = b.compare(_state(m, v), _state(2 * m, v), lambda i: "attn")["attn"]
    assert r["dir_cos"] == pytest.approx(1.0) and r["dir_norm_ratio"] == pytest.approx(2.0)


def test_unrelated_m_has_low_cosine_and_mismatched_params_refuse():
    rng = np.random.default_rng(2)
    v = rng.uniform(1e-6, 1e-4, 4000)
    r = b.compare(_state(rng.normal(size=4000), v), _state(rng.normal(size=4000), v), lambda i: "x")["x"]
    assert abs(r["dir_cos"]) < 0.1 and r["sqrt_v_corr"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        b.compare({0: {}}, {1: {}}, lambda i: "x")


def test_optimiser_names_follow_the_param_groups_not_named_parameters():
    """The optimiser's state index is its `param_groups` order (2-D weights first), not `named_parameters()`'s: the mapping
    the s3f gate got wrong (`c8ps3f_train.py` names via `named_parameters()`); `/challenge-pr` on #482, finding 2.
    A hand-built module with GPT-NeoX's parameter names (the tests' transformers is a stub), through the repo's own `make_opt`."""
    nn = torch.nn
    from trackC_writeup import c4_train as ct

    def block():
        return nn.ModuleDict({"input_layernorm": nn.LayerNorm(4), "attention": nn.ModuleDict({"dense": nn.Linear(4, 4)}),
                              "post_attention_layernorm": nn.LayerNorm(4), "mlp": nn.ModuleDict({"dense_h_to_4h": nn.Linear(4, 8)})})
    model = nn.ModuleDict({"gpt_neox": nn.ModuleDict({"layers": nn.ModuleList([block(), block()])})})
    opt = ct.make_opt(model)
    nm = b.optimizer_names(model, opt)
    plain = [n for n, _ in model.named_parameters()]
    assert len(plain) == 16 and sorted(nm) == sorted(plain) and len(set(nm)) == len(nm)
    assert nm != plain and sum(x != y for x, y in zip(nm, plain)) > len(plain) // 2
    n_dec = len(opt.param_groups[0]["params"])
    assert n_dec == 4 and all(n.endswith(".weight") and "layernorm" not in n for n in nm[:n_dec])   # decayed group first
    assert b.group_of_name("gpt_neox.layers.1.post_attention_layernorm.weight") != "attn"
    assert b.group_of_name("gpt_neox.layers.1.attention.dense.weight") == "attn"


def test_the_frozen_train_gate_labels_by_the_names_it_is_given_so_a_reuse_must_pass_optimizer_names():
    """`c8ps3f_train.gate_of` is frozen (its bytes are hashed in the run's meta) and labels a state index through the `names`
    list it is handed. `gate()` hands it `named_parameters()`'s order, which is not the optimiser's index order: the two
    labellings differ here, so a second foreign state (SEED_F 4) that reuses `gate_of` must pass `b.optimizer_names(model, opt)`
    (`/challenge-pr` round 7, finding 3; the s3f verdict survives the correction, status-C "C8′ (s3f)")."""
    nn = torch.nn
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c8ps3f_train as tf

    def block():
        return nn.ModuleDict({"input_layernorm": nn.LayerNorm(4), "attention": nn.ModuleDict({"dense": nn.Linear(4, 4)}),
                              "post_attention_layernorm": nn.LayerNorm(4), "mlp": nn.ModuleDict({"dense_h_to_4h": nn.Linear(4, 8)})})
    model = nn.ModuleDict({"gpt_neox": nn.ModuleDict({"layers": nn.ModuleList([block(), block()])})})
    opt = ct.make_opt(model)
    plain = [n for n, _ in model.named_parameters()]
    right = b.optimizer_names(model, opt)
    wrong_labels = [tf._group(i, plain) for i in range(len(plain))]
    right_labels = [tf._group(i, right) for i in range(len(plain))]
    assert wrong_labels != right_labels and sum(x != y for x, y in zip(wrong_labels, right_labels)) >= 4
