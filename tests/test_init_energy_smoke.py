"""tools/init_energy.forward against HF GPT-NeoX on the same weights (docs/PLAN_INIT_TRANSPORT.md X1).
Needs the real torch/transformers: ``SMOKE_REAL_DEPS=1 pytest -m smoke``."""
import numpy as np
import pytest

from tools import init_energy as ie

pytestmark = pytest.mark.smoke


@pytest.fixture
def float64_default():
    """HF builds its attention mask in the default dtype; under float32 the float64 minimum overflows."""
    import torch
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(before)


def _hf_states(ids, shape, seed):
    """Replay ``ie.forward``'s draws, in its order, into an HF model of the same shape."""
    import torch
    import transformers
    d, L, H = ie.SHAPES[shape]
    rng = np.random.default_rng(seed)
    ss, sw = np.sqrt(2 / (5 * d)), 2 / (L * np.sqrt(d))
    V = int(ids.max() + 1)
    cfg = transformers.GPTNeoXConfig(
        vocab_size=V, hidden_size=d, num_hidden_layers=L, num_attention_heads=H, intermediate_size=4 * d,
        max_position_embeddings=len(ids), rotary_pct=0.25, layer_norm_eps=1e-5, use_parallel_residual=True,
        hidden_act="gelu", attn_implementation="eager", use_cache=False)
    m = transformers.GPTNeoXForCausalLM(cfg).double().eval()

    def put(p, a):
        p.copy_(torch.from_numpy(np.ascontiguousarray(a)))

    with torch.no_grad():
        put(m.gpt_neox.embed_in.weight, rng.standard_normal((V, d)) * ss)
        for layer in m.gpt_neox.layers:
            for ln in (layer.input_layernorm, layer.post_attention_layernorm):
                ln.weight.fill_(1.0)
                ln.bias.zero_()
            put(layer.attention.query_key_value.weight, (rng.standard_normal((d, 3 * d)) * ss).T)
            put(layer.attention.dense.weight, (rng.standard_normal((d, d)) * sw).T)
            put(layer.mlp.dense_h_to_4h.weight, (rng.standard_normal((d, 4 * d)) * ss).T)
            put(layer.mlp.dense_4h_to_h.weight, (rng.standard_normal((4 * d, d)) * sw).T)
            for mod in (layer.attention.query_key_value, layer.attention.dense, layer.mlp.dense_h_to_4h,
                        layer.mlp.dense_4h_to_h):
                mod.bias.zero_()
        m.gpt_neox.final_layer_norm = torch.nn.Identity()
        out = m.gpt_neox(input_ids=torch.from_numpy(ids)[None], output_hidden_states=True)
    return [s[0].numpy() for s in out.hidden_states]


def test_forward_is_the_hf_forward(monkeypatch, float64_default):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    # d small enough that LayerNorm's epsilon matters as it does at 410m (embedding variance 2/(5d) = 4e-4 at 1024)
    monkeypatch.setitem(ie.SHAPES, "t", (1024, 2, 16))
    ids = ie.sequences()["repeated"]
    ours = ie.forward(ids, "t", np.random.default_rng(5))
    theirs = _hf_states(ids, "t", 5)
    assert len(ours) == len(theirs) == 3
    for a, b in zip(ours, theirs):
        assert np.linalg.norm(a - b) <= 1e-6 * np.linalg.norm(b)
    monkeypatch.setattr(ie, "LN_EPS", 0.0)                      # the first script: the check can see the gap
    bad = ie.forward(ids, "t", np.random.default_rng(5))
    assert np.linalg.norm(bad[-1] - theirs[-1]) > 1e-3 * np.linalg.norm(theirs[-1])
