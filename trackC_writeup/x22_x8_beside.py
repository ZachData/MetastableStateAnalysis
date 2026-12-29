"""
X22 X8, **post hoc** (from PR #496's review, after X8 was read): a LayerNorm gain can be traded against the weights
that read it without changing the function, and X8's norms move with that trade. Here each reader carries its
LayerNorm's gain (Q, K, V: the input LayerNorm; MLP in: the post-attention one; unembedding: the final one), and X8's
own invariants and word rules are applied. Not covered: one scale shared by every writer. CPU, weights only.

    python -m trackC_writeup.x22_x8_beside
"""
import json

import numpy as np

from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup import x22_x8 as x8


def gains(seed: int, step: int) -> dict:
    from transformers import AutoModelForCausalLM

    from trackA_force.a5_seeds import repo_for
    repo = repo_for(seed)
    cache = next(h for h in x8.HUBS if (h / f"models--{repo.replace('/', '--')}" / "refs" / f"step{step}").exists())
    sd = AutoModelForCausalLM.from_pretrained(repo, revision=f"step{step}", cache_dir=cache,
                                              local_files_only=True).state_dict()
    a = lambda k: sd[k].detach().double().numpy().copy()                     # noqa: E731
    g = {"final": a("gpt_neox.final_layer_norm.weight")}
    for l in range(x8.L):
        g[f"{l}.ln1"] = a(f"gpt_neox.layers.{l}.input_layernorm.weight")
        g[f"{l}.ln2"] = a(f"gpt_neox.layers.{l}.post_attention_layernorm.weight")
    return g


def fold(w: dict, g: dict) -> dict:
    """``w`` (x8.load's layout, input x output) with each reader's input scaled by its LayerNorm's gain."""
    out = dict(w)
    out["unembed"] = w["unembed"] * g["final"][None, :]                      # (vocab, d): logits = LN(x) @ U^T
    for l in range(x8.L):
        out[f"{l}.qkv"] = g[f"{l}.ln1"][:, None] * w[f"{l}.qkv"]             # (d, 3d)
        out[f"{l}.up"] = g[f"{l}.ln2"][:, None] * w[f"{l}.up"]               # (d, 4d)
    return out


def known_answer(w: dict, g: dict) -> float:
    """Gains x c per coordinate, readers / c: the folded weights, so the invariants, must not move."""
    rng = np.random.default_rng(96)
    g2, w2 = dict(g), dict(w)
    for l in range(x8.L):
        for ln, name in (("ln1", "qkv"), ("ln2", "up")):
            c = np.exp(rng.normal(0.0, 0.5, x8.D))
            g2[f"{l}.{ln}"] = g[f"{l}.{ln}"] * c
            w2[f"{l}.{name}"] = w[f"{l}.{name}"] / c[:, None]
    a, b = x8.flat(x8.invariants(fold(w, g))), x8.flat(x8.invariants(fold(w2, g2)))
    return max(abs(a[k] - b[k]) / max(abs(a[k]), 1e-12) for k in a)


def main() -> None:
    at = {step: [] for step in x8.STEPS}
    known = None
    for step in x8.STEPS:
        for seed in x8.SEEDS:
            w, g = x8.load(seed, step), gains(seed, step)
            at[step].append(x8.flat(x8.invariants(fold(w, g))))
            if (seed, step) == (1, x8.STEPS[1]):
                known = known_answer(w, g)
                if known > 1e-6:
                    raise RuntimeError(f"the known answer failed: {known:.2e}")
            print(f"seed {seed} step {step}", flush=True)
    w_ = x8.words(at[x8.STEPS[0]], at[x8.STEPS[1]])
    word, share, moved = x8.overall(w_)
    by = {}
    for key, v in w_.items():
        by.setdefault(key.rsplit(".", 1)[0], []).append(v["word"])
    kinds = ("shared", "partly", "not shared", "not moved")
    out = {"word_post_hoc": word, "share_shared_of_moved": share, "moved": moved, "known_gap": known,
           "by_invariant": {k: {x: v.count(x) for x in kinds} for k, v in by.items()}, "numbers": w_,
           "code": fingerprint(__file__, x8.__file__, x8.s0.__file__)}
    write_record(x8.OUT / "beside_gains.json", out, require=("numbers",), allow_constant={"numbers": "words repeat"})
    print(json.dumps({k: v for k, v in out.items() if k != "numbers"}))


if __name__ == "__main__":
    main()
