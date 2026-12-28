"""
Code and claim audit (2026-12-28): the induction row, "about four substantial heads in layers 5-15", rebuilt by
code that imports nothing of the 7d producers. All 384 heads of 410m at step 16000 knocked out one at a time (the
head's columns of the attention output matrix zeroed), and the rise in the second copy's next-token loss on 8
repeated random sequences. The sequences are the producer's (its seed, token range and length); they are inputs.
Then the named heads at steps 512-4000, for the formation dates. Against 7d's record. Tier 1; scores nothing.

    python -m trackC_writeup.audit1228_7d
"""
import json
from pathlib import Path

import numpy as np

from core.record_load import fingerprint, load_record

REPO = Path(__file__).resolve().parent.parent
HUB = REPO / "data" / "hf" / "hub"
STORED = REPO / "data" / "analysis" / "redundancy_catalog.json"
OUT = REPO / "data" / "trackC" / "audit1228"
SEED, N_REP, N_SEQS, LO, HI = 20260907, 96, 8, 1000, 40000
NAMED = ((5, 2), (7, 8), (12, 5), (8, 6), (11, 14))
EARLY_STEPS = (512, 1000, 2000, 4000)


def sequences():
    import torch
    rng = np.random.default_rng(SEED)
    return torch.tensor(np.stack([np.tile(rng.integers(LO, HI, size=N_REP), 2) for _ in range(N_SEQS)]))


def load(step: int):
    import torch
    from transformers import GPTNeoXForCausalLM
    return GPTNeoXForCausalLM.from_pretrained("EleutherAI/pythia-410m", revision=f"step{step}", cache_dir=str(HUB),
                                              local_files_only=True, torch_dtype=torch.float32).eval()


def loss(model, ids) -> float:
    """Mean next-token loss over the predictions of the second copy."""
    import torch
    with torch.no_grad():
        logits = model(ids, use_cache=False).logits[:, :-1].double()
    lp = logits.log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0]
    return float(-lp[:, N_REP - 1:].mean())


def without(model, ids, layer: int, head: int) -> float:
    w = model.gpt_neox.layers[layer].attention.dense.weight.data
    dh = w.shape[1] // model.config.num_attention_heads
    keep = w[:, head * dh:(head + 1) * dh].clone()
    w[:, head * dh:(head + 1) * dh] = 0
    out = loss(model, ids)
    w[:, head * dh:(head + 1) * dh] = keep
    return out


def main() -> None:
    import torch
    from core.records import write_record
    torch.set_num_threads(4)
    ids = sequences()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "7d.json"
    code = fingerprint(__file__)
    old = load_record(path, expect={"code": code})
    rec = {"code": code, "heads": {}, "steps": {}} if old is None else old
    rec.pop("_populated", None)
    save = lambda: write_record(path, rec, require=("heads",), allow_constant={"heads": "a first head"})  # noqa: E731
    model = load(16000)
    rec["base"] = loss(model, ids)
    print(f"step 16000 base {rec['base']:.4f}", flush=True)
    for l in range(model.config.num_hidden_layers):
        for h in range(model.config.num_attention_heads):
            key = f"L{l}H{h}"
            if key not in rec["heads"]:
                rec["heads"][key] = without(model, ids, l, h) - rec["base"]
        save()
        print(f"layer {l} done", flush=True)
    for step in EARLY_STEPS:
        if str(step) not in rec["steps"]:
            model = load(step)
            base = loss(model, ids)
            rec["steps"][str(step)] = {"base": base, **{f"L{l}H{h}": without(model, ids, l, h) - base
                                                       for l, h in NAMED}}
            save()
            print(step, rec["steps"][str(step)], flush=True)
    was = json.loads(STORED.read_text())
    stored = {r["head"]: r["dnll"] for r in was["heads"]}
    d = rec["heads"]
    rec["compare"] = {"max_abs_gap": max(abs(d[k] - stored[k]) for k in d), "base_stored": was["baseline_nll"],
                      **{f"above_{t}": sum(v > t for v in d.values()) for t in (0.05, 0.2, 1.0)},
                      "top10": sorted(d, key=d.get, reverse=True)[:10],
                      "top10_stored": sorted(stored, key=stored.get, reverse=True)[:10],
                      "median": float(np.median(list(d.values())))}
    save()
    print(json.dumps(rec["compare"], indent=1), flush=True)


if __name__ == "__main__":
    main()
