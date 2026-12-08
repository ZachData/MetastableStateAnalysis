"""C8′ (s1′b): partition P's builder check (`c8ps1bp.py`), on planted state dicts."""
import pytest

from trackC_writeup import c8ps1bp as bp

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO, through c8ps3


def _sd(v):
    import torch
    ks = [f"gpt_neox.layers.{b}.{x}" for b in range(6) for x in
          ("mlp.dense_h_to_4h.weight", "mlp.dense_4h_to_h.bias", "attention.dense.weight", "input_layernorm.weight")]
    ks += ["gpt_neox.embed_in.weight"]
    return {k: torch.full((2, 2), float(v)) for k in ks}


def test_check_state_planted():
    r = bp.check_state(_sd(1.0), _sd(0.0))
    assert r["covers_exactly"] and r["n_mlp_params"] == r["n_covered"] == 12
    assert r["n_in_all_equals_in_mlp"] == r["n_entries"] == 25
