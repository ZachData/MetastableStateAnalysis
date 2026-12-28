"""
Code and claim audit (2026-12-28): the OV-edit row ("editing every head's OV map does not undo the energy
break"), rebuilt from `design-S2.md`'s formulas by code that imports nothing of `trackS_subspace`. Per head
K = Pi W_O W_V diag(gamma) Pi, the map applied to the attention-weighted LayerNorm-normalised input. The edited
model adds P_h x_hat (K' - K)^T to each attention block's output. K' is: sym (the symmetric part), schur (the
2 x 2 blocks of K's real Schur form on col(Pi W_O) made symmetric), own128 (that head's K at step 128).
V = E_1's falls over the 7 prompts, against the S2 records (made on the GPU). The random controls are not rebuilt.
Tier 1; scores nothing.

    python -m trackC_writeup.audit1228_s2 [--steps 512 ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from core.config import PROMPTS
from core.record_load import fingerprint, load_record

REPO = Path(__file__).resolve().parent.parent
HUB = REPO / "data" / "hf" / "hub"
STORED = REPO / "data" / "trackS" / "s2" / "2026-10-21-u2"
OUT = REPO / "data" / "trackC" / "audit1228"
STEPS = (512, 1000, 2000, 4000, 143000, 0, 256)
NAMES = ("camus_letranger", "hdbscan_code", "homer_iliad", "latex_monograph",
         "paper_excerpt", "sullivan_ballou", "wiki_paragraph")
ARMS = ("base", "sym", "schur", "own128")
TOL, MAX_TOKENS = 1e-3, 512


def e1(h: np.ndarray) -> float:
    x = h.astype(np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return float(np.exp(x @ x.T).sum() / (2 * len(x) ** 2))


def falls(e) -> int:
    e = np.asarray(e)
    return int(((e[:-1] - e[1:]) / np.abs(e[:-1]) > TOL).sum())


def load(step: int):
    import torch
    from transformers import GPTNeoXForCausalLM
    return GPTNeoXForCausalLM.from_pretrained("EleutherAI/pythia-410m", revision=f"step{step}", cache_dir=str(HUB),
                                              local_files_only=True, torch_dtype=torch.float32,
                                              attn_implementation="eager").eval()


def heads_of(model):
    """Per (layer, head): B = Pi W_O (d x k) and C = W_V diag(gamma) Pi (k x d), float64."""
    cfg = model.config
    d, H = cfg.hidden_size, cfg.num_attention_heads
    k = d // H
    out = []
    for layer in model.gpt_neox.layers:
        qkv = layer.attention.query_key_value.weight.detach().numpy().astype(np.float64)
        dense = layer.attention.dense.weight.detach().numpy().astype(np.float64)
        gamma = layer.input_layernorm.weight.detach().numpy().astype(np.float64)
        row = []
        for h in range(H):
            W_V = qkv[h * 3 * k + 2 * k:h * 3 * k + 3 * k]          # per head: q, k, v blocks of k rows
            W_O = dense[:, h * k:(h + 1) * k]
            B = W_O - W_O.mean(0, keepdims=True)
            C = W_V * gamma[None, :]
            C = C - C.mean(1, keepdims=True)
            row.append((B, C))
        out.append(row)
    return out


def delta_of(arm: str, B, C, at128) -> tuple:
    """(left, right) with K' - K = left @ right."""
    if arm == "own128":
        B1, C1 = at128
        return np.hstack([B1, -B]), np.vstack([C1, C])
    if arm == "sym":                       # (K^T - K) / 2
        return np.hstack([C.T / 2, -B / 2]), np.vstack([B.T, C])
    import scipy.linalg as sl
    U, R = np.linalg.qr(B)
    S, V = sl.schur(R @ (C @ U), output="real")
    S2, i = S.copy(), 0
    while i < len(S):
        if i + 1 < len(S) and S[i + 1, i] != 0.0:
            S2[i:i + 2, i:i + 2] = (S[i:i + 2, i:i + 2] + S[i:i + 2, i:i + 2].T) / 2
            i += 2
        else:
            i += 1
    UV = U @ V
    return UV @ (S2 - S), UV.T


def forward(model, ids: dict, deltas) -> int:
    """V over the prompts; ``deltas`` per (layer, head) float32 (left, right), or None for the model itself."""
    import torch
    seen, hooks = {}, []
    if deltas is not None:
        for l, layer in enumerate(model.gpt_neox.layers):
            def pre(m, a, l=l):
                x = a[0]
                seen[l] = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, keepdim=True, unbiased=False) + m.eps)

            def post(m, a, out, l=l):
                P = next(t for t in out[1:] if torch.is_tensor(t) and t.dim() == 4)[0]     # H x n x n
                x = seen[l][0]
                add = sum(P[h] @ ((x @ right.T) @ left.T) for h, (left, right) in enumerate(deltas[l]))
                return (out[0] + add[None],) + tuple(out[1:])

            hooks += [layer.input_layernorm.register_forward_pre_hook(pre),
                      layer.attention.register_forward_hook(post)]
    total = 0
    with torch.no_grad():
        for x in ids.values():
            out = model.gpt_neox(torch.tensor([x]), output_hidden_states=True, output_attentions=deltas is not None,
                                 use_cache=False)
            total += falls([e1(h[0].numpy()) for h in out.hidden_states])
    for h in hooks:
        h.remove()
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, nargs="+", default=list(STEPS))
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer
    from core.records import write_record
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", revision="step143000")
    ids = {n: tok(PROMPTS[n], truncation=True, max_length=MAX_TOKENS)["input_ids"] for n in NAMES}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "s2.json"
    code = fingerprint(__file__)
    old = load_record(path, expect={"code": code})
    rec = {"code": code, "V": {}} if old is None else old
    rec.pop("_populated", None)
    at128 = None
    for step in a.steps:
        row = rec["V"].setdefault(str(step), {})
        if all(k in row for k in ARMS):
            continue
        if at128 is None:
            at128 = heads_of(load(128))
        model = load(step)
        heads = heads_of(model)
        was = json.loads((STORED / f"arms_{step}.json").read_text())["configs"]
        gates = json.loads((STORED / f"gates_{step}.json").read_text())["configs"]
        stored = {"base": was["base"]["V"], "sym": was["a"]["V"], "schur": was["b"]["V"],
                  "own128": gates["g3p"]["V"] if "g3p" in gates else None}
        for arm in ARMS:
            if arm in row or (arm == "own128" and stored[arm] is None):
                continue
            deltas = None
            if arm != "base":
                deltas = [[tuple(torch.from_numpy(np.ascontiguousarray(m, dtype=np.float32))
                                 for m in delta_of(arm, *heads[l][h], at128[l][h]))
                           for h in range(len(heads[l]))] for l in range(len(heads))]
            row[arm] = {"V": forward(model, ids, deltas), "stored": stored[arm]}
            write_record(path, rec, require=("V",), allow_constant={"V": "a first record can hold one count and its stored twin"})
            print(f"step {step} {arm}: V {row[arm]['V']} (stored {stored[arm]})", flush=True)
        del model, heads


if __name__ == "__main__":
    main()
