"""
Audit of the paper's "neither edit undoes the break" (S2, figure 3): the 40 matched random edits of each of the two
OV edits, rebuilt at the five labelled steps. Its own forward (the class in `audit1228_u4`, checked here against the
library's hidden states), its own K, edits and controls from design-S2.md: a control is alpha K + X, alpha K the
edit's component along K and X a random direction in the edit's span, orthogonal to K there, of the edit's remaining
size. Its own draws, so the ranges need not equal the record's; the unedited and edited counts should. Shared: the
definitions, the released weights, the prompt texts. Tier 1; scores nothing.

    python -m trackC_writeup.audit1228_s2ctl
"""
import json
import time
from pathlib import Path

import numpy as np

from core.config import PROMPTS
from core.record_load import fingerprint, load_record
from core.records import write_record
from trackC_writeup.audit1228_a5 import MAX_TOKENS, NAMES, e1, falls
from trackC_writeup.audit1228_u4 import Forward

REPO = Path(__file__).resolve().parent.parent
HUB = REPO / "data" / "hf" / "hub"
STORED = REPO / "data" / "trackS" / "s2" / "2026-10-21-u2"
OUT = REPO / "data" / "trackC" / "audit1228"
STEPS, ARMS, N_CTL = (512, 1000, 2000, 4000, 143000), ("a", "b"), 40


class Prompts(Forward):
    """`Forward` with its rotary table long enough for the prompts, cut to each one's length."""

    def __init__(self, model):
        super().__init__(model)
        import torch
        cfg = model.config
        base = cfg.rope_parameters["rope_theta"] if hasattr(cfg, "rope_parameters") else cfg.rotary_emb_base
        ang = torch.outer(torch.arange(MAX_TOKENS).float(), 1.0 / (base ** (torch.arange(0, self.rot, 2).float() / self.rot)))
        self.full = torch.cat([ang, ang], -1)

    def states(self, ids, edits=None):
        """The 25 hidden states of one prompt; ``edits[l]`` = {head: (Q, D)} with K' - K = Q D Q^T."""
        import torch
        n = ids.shape[1]
        self.cos, self.sin = self.full[:n].cos(), self.full[:n].sin()
        self.mask = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
        x = self.m.gpt_neox.embed_in(ids)
        out = [x]
        for l in range(len(self.m.gpt_neox.layers)):
            edit = None if edits is None else {h: ((Q @ D), Q.T) for h, (Q, D) in edits[l].items()}
            x = self.layer(l, x, edit)
            out.append(x)
        out[-1] = self.m.gpt_neox.final_layer_norm(out[-1])
        return out


def frames(fw) -> list:
    """Per (layer, head): Q an orthonormal basis of both of K's spaces, K in it, and a basis of col(Pi W_O) there."""
    out = []
    k = fw.k
    for L in fw.m.gpt_neox.layers:
        qkv = L.attention.query_key_value.weight.detach().numpy().astype(np.float64)
        dense = L.attention.dense.weight.detach().numpy().astype(np.float64)
        gamma = L.input_layernorm.weight.detach().numpy().astype(np.float64)
        row = []
        for h in range(fw.H):
            B = dense[:, h * k:(h + 1) * k]
            B = B - B.mean(0, keepdims=True)
            C = (qkv[h * 3 * k + 2 * k:(h + 1) * 3 * k] * gamma).T
            C = C - C.mean(0, keepdims=True)
            Q, R = np.linalg.qr(np.hstack([B, C]))
            Bq, Cq = R[:, :k], R[:, k:]
            row.append((Q, Bq @ Cq.T, np.linalg.qr(Bq)[0]))
        out.append(row)
    return out


def edit(arm: str, K: np.ndarray, U: np.ndarray) -> tuple:
    """(D = K' - K in the frame, the basis of the span its controls are drawn in)."""
    import scipy.linalg as sl
    if arm == "a":                                        # the symmetric part
        return (K.T - K) / 2, np.eye(len(K))
    T, V = sl.schur(U.T @ K @ U, output="real")           # each 2 x 2 block made symmetric
    S, i = T.copy(), 0
    while i < len(T):
        if i + 1 < len(T) and T[i + 1, i] != 0.0:
            S[i:i + 2, i:i + 2] = (T[i:i + 2, i:i + 2] + T[i:i + 2, i:i + 2].T) / 2
            i += 2
        else:
            i += 1
    return U @ V @ (S - T) @ V.T @ U.T, U


def control(K: np.ndarray, D: np.ndarray, W: np.ndarray, rng) -> np.ndarray:
    alpha = (D * K).sum() / (K * K).sum()
    X = W @ rng.standard_normal((W.shape[1], W.shape[1])) @ W.T
    Kw = W @ (W.T @ K @ W) @ W.T
    X = X - (X * Kw).sum() / (Kw * Kw).sum() * Kw
    return alpha * K + X * (np.linalg.norm(D - alpha * K) / np.linalg.norm(X))


def main() -> None:
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    torch.set_num_threads(8)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", revision="step143000")
    ids = {n: torch.tensor([tok(PROMPTS[n], truncation=True, max_length=MAX_TOKENS)["input_ids"]]) for n in NAMES}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "s2ctl.json"
    code = fingerprint(__file__, REPO / "trackC_writeup" / "audit1228_u4.py")
    old = load_record(path, expect={"code": code})
    rec = {"code": code, "cells": {}} if old is None else old
    rec.pop("_populated", None)
    for step in STEPS:
        if all(f"{step}_{a}" in rec["cells"] for a in ARMS):
            continue
        model = GPTNeoXForCausalLM.from_pretrained("EleutherAI/pythia-410m", revision=f"step{step}",
                                                   cache_dir=str(HUB), local_files_only=True,
                                                   torch_dtype=torch.float32, attn_implementation="eager").eval()
        was = json.loads((STORED / f"arms_{step}.json").read_text())["configs"]
        drawn = json.loads((STORED / f"gates_{step}.json").read_text())["configs"]       # the record's 40 controls
        with torch.no_grad():
            fw = Prompts(model)
            fr = frames(fw)
            Qs = [[torch.from_numpy(Q.astype(np.float32)) for Q, _, _ in row] for row in fr]

            def count(Ds) -> int:
                edits = None if Ds is None else [
                    {h: (Qs[l][h], torch.from_numpy(np.ascontiguousarray(D, dtype=np.float32)))
                     for h, D in enumerate(row)} for l, row in enumerate(Ds)]
                return sum(falls([e1(s[0].numpy()) for s in fw.states(x, edits)]) for x in ids.values())

            lib = model.gpt_neox(ids[NAMES[0]], output_hidden_states=True, use_cache=False).hidden_states
            gap = max(float((a - b).abs().max()) for a, b in zip(fw.states(ids[NAMES[0]]), lib))
            base = count(None)
            if gap > 1e-2 or base != was["base"]["V"]:
                raise RuntimeError(f"step {step}: the forward is not the model's ({gap:.1e}, V {base})")
            for arm in ARMS:
                name = f"{step}_{arm}"
                if name in rec["cells"]:
                    continue
                t0 = time.time()
                per = [[edit(arm, K, U) for _, K, U in row] for row in fr]
                V = count([[D for D, _ in row] for row in per])
                rng = np.random.default_rng([1228, step, ARMS.index(arm)])
                ctl = [count([[control(fr[l][h][1], D, W, rng) for h, (D, W) in enumerate(row)]
                              for l, row in enumerate(per)]) for _ in range(N_CTL)]
                theirs = [drawn[f"ctl_{arm}_{d}"]["V"] for d in range(N_CTL)]
                label = "lower" if V < min(ctl) else "higher" if V > max(ctl) else "as its controls"
                tl = ("lower" if was[arm]["V"] < min(theirs) else
                      "higher" if was[arm]["V"] > max(theirs) else "as its controls")
                rec["cells"][name] = {"base": base, "V": V, "their_V": was[arm]["V"], "ctl": ctl,
                                      "range": [min(ctl), float(np.median(ctl)), max(ctl)],
                                      "their_range": [min(theirs), float(np.median(theirs)), max(theirs)],
                                      "label": label, "their_label": tl, "max_state_gap": gap}
                write_record(path, rec, require=("cells",), allow_constant={"cells": "counts may coincide"})
                print(name, "V", V, was[arm]["V"], "ctl", rec["cells"][name]["range"],
                      rec["cells"][name]["their_range"], label, "|", tl, f"{time.time() - t0:.0f}s", flush=True)
        del model, fw, fr, Qs


if __name__ == "__main__":
    main()
