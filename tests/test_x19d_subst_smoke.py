"""trackC_writeup/x19d_subst.py: the pass and its planted edits on a tiny random GPT-NeoX.
Needs the real torch/transformers: ``SMOKE_REAL_DEPS=1 pytest -m smoke``."""
import numpy as np
import pytest

from trackC_writeup import x19d_subst as s

pytestmark = pytest.mark.smoke


@pytest.fixture(scope="module")
def tiny():
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = tf.GPTNeoXConfig(vocab_size=50, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
                           intermediate_size=64, max_position_embeddings=64, attention_dropout=0.0,
                           hidden_dropout=0.0, use_parallel_residual=True, rotary_pct=0.25)
    cfg._attn_implementation = "eager"
    model = tf.GPTNeoXForCausalLM(cfg).eval()
    ids = [[1, 7, 3, 9, 7, 3, 11, 7, 2, 9], [4, 8, 8, 5, 4, 6, 4]]
    return model, ids


def test_the_pass_reconstructs_every_state(tiny):
    model, ids = tiny
    r = s.measure(model, ids)
    assert r["recon"] < s.RECON_TOL
    assert len(r["attn_by_block"]) == 3 and len(r["er_by_state"]) == 4
    assert set(r["q"]) == set(s.QS) and r["pairs"] > 0


def test_attention_off_gives_the_known_answers(tiny):
    model, ids = tiny
    r = s.measure(model, ids, plant="attn_off")
    assert r["q"]["attn"] == pytest.approx(0.0, abs=1e-12)
    assert r["q"]["part"] == pytest.approx(1.0, abs=s.KNOWN_TOL)
    assert r["part_worst"] == pytest.approx(1.0, abs=s.KNOWN_TOL)
    assert r["recon"] < s.RECON_TOL


def test_planted_mlp_write_moves_block_zero_by_the_planted_amount(tiny):
    model, ids = tiny
    plain, planted = s.measure(model, ids), s.measure(model, ids, plant="mlp_write")
    assert np.asarray(planted["block0_mlp"]) - np.asarray(plain["block0_mlp"]) == pytest.approx(-s.PLANT_C, abs=1e-5)
    assert planted["q"]["mlp"] < plain["q"]["mlp"]
    assert planted["recon"] < s.RECON_TOL


def test_hooks_are_removed(tiny):
    model, ids = tiny
    a = s.measure(model, ids)
    s.measure(model, ids, plant="attn_off")
    assert s.measure(model, ids)["q"] == a["q"]


def test_skew_share_reads_a_model_that_requires_grad(tiny):
    model, _ = tiny
    if not hasattr(model.gpt_neox.layers[0].attention, "num_attention_heads"):
        # CI's newest transformers<5 (4.57) dropped it; `x19d_train` is hashed into the 160m resume state.
        # Strict: once `cores` is fixed, `raises` fails and this branch has to go
        with pytest.raises(AttributeError):
            s.skew_share(model)
        pytest.xfail("x19d_train.cores reads attention.num_attention_heads: fix after the 160m arms are read")
    assert any(p.requires_grad for p in model.parameters())
    assert 0.0 <= s.skew_share(model) <= 1.0
