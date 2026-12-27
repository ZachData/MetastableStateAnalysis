"""trackC_writeup/x13w.py on a tiny random GPT-NeoX: the decomposition is exact, centring removes a component's
position mean, and centring a planted component removes the plant. Run with SMOKE_REAL_DEPS=1."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.smoke

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="module")
def model():
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = tf.GPTNeoXConfig(vocab_size=64, hidden_size=32, num_hidden_layers=6, num_attention_heads=4,
                           intermediate_size=64, max_position_embeddings=64, attn_implementation="eager")
    return tf.GPTNeoXForCausalLM(cfg).eval()


@pytest.fixture(scope="module")
def x():
    return np.random.default_rng(0).integers(0, 64, (4, 24))


def test_the_components_sum_to_each_blocks_input(model, x):
    from trackC_writeup import x13w as w
    r = w.pass_rows(model, x, batch=2)
    assert r["sum_err"] < 1e-5 and set(r["means"]) == set(w.components(5))


def test_centring_zeroes_a_components_mean_and_removes_a_plant(model, x):
    import torch
    from trackC_writeup import x13w as w
    plain = w.pass_rows(model, x, batch=2)
    cut = w.pass_rows(model, x, centre=["a1"], batch=2)
    assert np.abs(cut["means"]["a1"]).max() < 1e-6 and np.abs(plain["means"]["a1"]).max() > 1e-6
    v = torch.full((32,), 5.0)
    planted = w.pass_rows(model, x, add={"a1": v}, batch=2)
    np.testing.assert_allclose(planted["means"]["a1"] - plain["means"]["a1"], 5.0, rtol=1e-5)
    back = w.pass_rows(model, x, centre=["a1"], add={"a1": v}, batch=2)
    for b in back["in_var"]:
        assert back["in_var"][b] == pytest.approx(cut["in_var"][b], rel=1e-4)
    assert w.writers(w.shares(planted["means"], 3)) == ["a1"]


def test_input_error_sees_a_permutation_that_variance_does_not():
    """The planted check must compare the inputs: shuffled positions keep the variance (CodeRabbit, #495)."""
    import torch
    from trackC_writeup import x13w as w
    x = torch.arange(12.0).reshape(6, 2)
    same = {3: [x.clone()]}
    assert w.input_error(same, {3: [x]}) == 0.0
    assert float(x[torch.randperm(6, generator=torch.Generator().manual_seed(1))].var()) == float(x.var())
    assert w.input_error({3: [x.flip(0)]}, {3: [x]}) > 0.5
