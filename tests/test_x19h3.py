"""X19h‴ (`trackC_writeup/x19h3.py`): selection rule, readings, and the one-head replacement on a tiny model."""
import numpy as np
import pytest

from trackC_writeup import x19h, x19h3

pytestmark = pytest.mark.pure


def test_control_set_repeats_nobody():
    for it in x19h3.control_set(n=40):
        assert len({it["io"], it["s"], it["third"]}) == 3
        assert it["text"].count(it["third"]) == 1 and it["text"].count(it["io"]) == 1


def test_pick_needs_both_gains_and_ranks_by_validation():
    dld, dlp, val = np.zeros((2, 4)), np.zeros((2, 4)), np.zeros((2, 4))
    for m, a, b, v in [((0, 0), 1, 1, 0.1), ((0, 1), 1, -1, 9.0), ((1, 2), 1, 1, 0.5), ((1, 3), -1, 1, 9.0)]:
        dld[m], dlp[m], val[m] = a, b, v
    assert x19h3.pick(dld, dlp, val) == [(0, 0), (1, 2)]
    assert x19h3.pick(dld, dlp, val, k=1) == [(1, 2)]


@pytest.mark.parametrize("acc, t, z, head", [
    ({1000: 0.7, 2000: 0.6}, ("raises", "raises"), ("inside", "inside"), "no floor"),
    ({1000: 0.4, 2000: 0.4}, ("raises", "raises"), ("inside", "inside"), "reaches IOI (t raises)"),
    ({1000: 0.6, 2000: 0.4}, ("raises", "inside"), ("inside", "inside"), "not shown"),
    ({1000: 0.4, 2000: 0.4}, ("raises", "inside"), ("inside", "inside"), "single cells")])
def test_seed_reading_counts_only_floor_steps(acc, t, z, head):
    cells = {"t": {1000: t[0], 2000: t[1]}, "z": {1000: z[0], 2000: z[1]}}
    assert x19h3.seed_reading(acc, cells)["headline"] == head


def test_gate_and_read_refuse_missing_or_failed_records(tmp_path):
    import json

    def put(name, rec):
        (tmp_path / name).write_text(json.dumps(rec))

    for s in x19h3.SEEDS:
        put(f"select_s{s}.json", {"code": x19h3.code_sha(), "overlap_paper": ["a"] * x19h3.OVERLAP_BAR, "set": []})
    assert len(x19h3.failures(tmp_path)) == 4                                     # nothing run: not a pass
    known = {k: {"pass": True} for k in ("arm", "z", "readback", "wiring", "x19h")}
    for s in x19h3.SEEDS:
        for t in x19h3.STEPS:
            put(f"s{s}_step{t}.json", {"code": x19h3.code_sha(), "known": known,
                                      "configs": {str(i): 0 for i in range(2 + 4 * x19h3.N_DRAW)}})
    assert x19h3.failures(tmp_path) == []
    put("s0_step1000.json", {"code": "other", "known": {**known, "wiring": {"pass": False}}, "configs": {}})
    assert len(x19h3.failures(tmp_path)) == 3
    with pytest.raises(x19h3.X19h3Error):
        x19h3.cmd_read(tmp_path)


def test_contributions_rebuild_and_zero_check_on_a_tiny_neox():
    # needs real torch and transformers: SMOKE_REAL_DEPS=1 pytest tests/test_x19h3.py (else conftest's stubs)
    import os
    if os.environ.get("SMOKE_REAL_DEPS") != "1":
        pytest.skip("SMOKE_REAL_DEPS is not set")
    import torch
    import transformers
    torch.manual_seed(0)
    cfg = transformers.GPTNeoXConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                     intermediate_size=64, max_position_embeddings=64,
                                     attn_implementation="eager")
    model = transformers.GPTNeoXForCausalLM(cfg).eval()
    enc = [[1, 2, 3, 4, 5], [6, 7, 8], [9, 10, 11, 12, 13], [14, 15, 16]]
    c, batches = x19h3.contributions(model, enc)
    caught = {}
    hk = model.gpt_neox.layers[1].attention.register_forward_hook(lambda m, a, o: caught.__setitem__("o", o[0]))
    with torch.no_grad():
        model(torch.tensor([enc[0]]))
    hk.remove()
    want = c[1, :, 0].sum(0) + model.gpt_neox.layers[1].attention.dense.bias
    assert torch.allclose(want, caught["o"][0, -1], atol=1e-5)

    class Tok:
        def __call__(self, s, add_special_tokens=False):
            return {"input_ids": [x19h.NAMES.index(s.strip()) + 20]}

    items = [{"io": "Mary", "s": "John"}, {"io": "Tom", "s": "Bob"}] * 2
    before = model.gpt_neox.layers[1].attention.dense.weight.clone()
    assert x19h3.zero_check(model, Tok(), items, enc, batches, c) <= x19h3.ZERO_TOL
    assert torch.equal(before, model.gpt_neox.layers[1].attention.dense.weight)   # the columns were restored
    a, _ = x19h3.scores(model, Tok(), items, enc, batches)
    hook = x19h3.Replace(model.gpt_neox.layers[0], -c[0, 1])
    b, _ = x19h3.scores(model, Tok(), items, enc, batches, hook)
    hook.close()
    assert not np.allclose(a, b)                                                    # the hook does something
