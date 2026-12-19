"""C8′ (c)'s labels (`trackC_writeup/design-C8pc.md`)."""
import pytest

from trackC_writeup import c8p_c as m

pytestmark = pytest.mark.pure


def test_early_label():
    assert m.early_label(0.4, 0.6) == "instrument's"
    assert m.early_label(0.9, 0.1) == "curvature"
    assert m.early_label(0.4, 0.3) == "partly"
    assert m.early_label(0.9, None) == "partly"


def test_settled_label_and_agree():
    assert m.settled_label(0.7) == "minibatch-inflated"
    assert m.settled_label(0.97) == "batch-stable"
    assert m.settled_label(0.9) == "partly"
    assert m.agree(["a", "a"]) == "a"
    assert m.agree(["a", "b"]) == "mixed"


def test_group_of():
    assert m.group_of("gpt_neox.embed_in.weight") == "embed_in"
    assert m.group_of("embed_out.weight") == "embed_out"
    assert m.group_of("gpt_neox.layers.0.attention.query_key_value.weight") == "attention"
    assert m.group_of("gpt_neox.layers.3.mlp.dense_4h_to_h.bias") == "mlp"
    assert m.group_of("gpt_neox.layers.1.input_layernorm.weight") == "layernorm"
    assert m.group_of("gpt_neox.final_layer_norm.bias") == "layernorm"
