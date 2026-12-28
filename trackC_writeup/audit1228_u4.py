"""
Audit of the findings page's flip row (C10 U4): "flipping one layer at a time, the repulsive part costs copying
beyond matched random edits and the attractive part does not", rebuilt at step 1000 only by separate code. Its own
GPT-NeoX forward from the weights (checked against the library's first), its own flip and mirror of each head's
K = Pi W_O W_V diag(gamma) Pi on col(Pi W_O), its own 20 random edits per cell of the same size in that span,
orthogonal to K's part there. All controls are size-matched: the producer's were for every cell it called specific
at this step; its other cells matched damage, so a cell it did not call specific is compared under another control.
G is 7d's repeated-token copying gain on the same 16 sequences. Shared: the definitions (design-S2.md,
design-C10.md), the released weights and the probe's seed. Tier 1; scores nothing.

    python -m trackC_writeup.audit1228_u4
"""
import json
import time
from pathlib import Path

import numpy as np

from core.record_load import fingerprint, load_record
from core.records import write_record

REPO = Path(__file__).resolve().parent.parent
HUB = REPO / "data" / "hf" / "hub"
THEIRS = REPO / "data" / "trackC" / "c10" / "2026-12-15-u4" / "readings.json"
OUT = REPO / "data" / "trackC" / "audit1228"
STEP, N_CTL, REP, SEQS, SEED = 1000, 20, 96, 16, 20260907


def load():
    import torch
    from transformers import GPTNeoXForCausalLM
    return GPTNeoXForCausalLM.from_pretrained("EleutherAI/pythia-410m", revision=f"step{STEP}", cache_dir=str(HUB),
                                              local_files_only=True, torch_dtype=torch.float32,
                                              attn_implementation="eager").eval()


def probe():
    import torch
    rng = np.random.default_rng(SEED)
    return torch.as_tensor(np.stack([np.tile(rng.integers(1000, 40000, size=REP), 2) for _ in range(SEQS)]))


class Forward:
    """The parallel-residual GPT-NeoX forward, one layer at a time, so an edit at layer l reruns l onward only."""

    def __init__(self, model):
        import torch
        cfg = model.config
        self.m, self.H = model, cfg.num_attention_heads
        self.d = cfg.hidden_size
        self.k = self.d // self.H
        self.rot = int(self.k * cfg.rotary_pct)
        base = model.config.rope_parameters["rope_theta"] if hasattr(cfg, "rope_parameters") else cfg.rotary_emb_base
        inv = 1.0 / (base ** (torch.arange(0, self.rot, 2).float() / self.rot))
        ang = torch.outer(torch.arange(2 * REP).float(), inv)
        self.cos = torch.cat([ang, ang], -1).cos()
        self.sin = torch.cat([ang, ang], -1).sin()
        self.mask = torch.triu(torch.ones(2 * REP, 2 * REP, dtype=torch.bool), 1)

    def rotate(self, x):
        import torch
        a, rest = x[..., :self.rot], x[..., self.rot:]
        h = self.rot // 2
        turned = torch.cat([-a[..., h:], a[..., :h]], -1)
        return torch.cat([a * self.cos + turned * self.sin, rest], -1)

    def layer(self, l: int, x, edit=None):
        """``edit`` = per head (left d x k, right k x d) with K' - K = left @ right, or None."""
        import torch
        L = self.m.gpt_neox.layers[l]
        B, n, _ = x.shape
        a = L.input_layernorm(x)
        q, k, v = L.attention.query_key_value(a).view(B, n, self.H, 3 * self.k).transpose(1, 2).chunk(3, -1)
        q, k = self.rotate(q), self.rotate(k)
        P = (q @ k.transpose(-1, -2) / self.k ** 0.5).masked_fill(self.mask, float("-inf")).softmax(-1)
        out = L.attention.dense((P @ v).transpose(1, 2).reshape(B, n, self.d))
        if edit is not None:
            z = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, keepdim=True, unbiased=False)
                                                            + L.input_layernorm.eps)
            for h, (left, right) in edit.items():
                out = out + P[:, h] @ ((z @ right.T) @ left.T)
        mlp = L.mlp.dense_4h_to_h(torch.nn.functional.gelu(L.mlp.dense_h_to_4h(L.post_attention_layernorm(x))))
        return x + out + mlp

    def states(self, ids):
        """The input of every layer on the unedited model."""
        x = [self.m.gpt_neox.embed_in(ids)]
        for l in range(len(self.m.gpt_neox.layers) - 1):
            x.append(self.layer(l, x[-1]))
        return x

    def logits(self, x_l, l: int, edit=None):
        x = self.layer(l, x_l, edit)
        for j in range(l + 1, len(self.m.gpt_neox.layers)):
            x = self.layer(j, x)
        return self.m.embed_out(self.m.gpt_neox.final_layer_norm(x))


def gain(logits, ids) -> float:
    """Mean NLL on the first half's positions minus that on the second half's."""
    import torch
    lp = torch.log_softmax(logits[:, :-1].float(), -1)
    nll = -lp.gather(-1, ids[:, 1:, None])[..., 0]
    return float(nll[:, :REP - 1].mean() - nll[:, REP - 1:].mean())


def head_parts(fw, l: int, h: int):
    """(U, T, K'-K size helper): U an orthonormal basis of col(Pi W_O), T = U^T K U."""
    L = fw.m.gpt_neox.layers[l]
    k = fw.k
    W_V = L.attention.query_key_value.weight.detach()[h * 3 * k + 2 * k:(h + 1) * 3 * k].numpy().astype(np.float64)
    W_O = L.attention.dense.weight.detach()[:, h * k:(h + 1) * k].numpy().astype(np.float64)
    gamma = L.input_layernorm.weight.detach().numpy().astype(np.float64)
    B = W_O - W_O.mean(0, keepdims=True)
    C = W_V * gamma
    C = C - C.mean(1, keepdims=True)
    U, R = np.linalg.qr(B)
    return U, R @ (C @ U)


def turned(T: np.ndarray, kind: str) -> np.ndarray:
    """T with the real part of every repulsive (``flip``) or attractive (``mirror``) eigenvalue negated."""
    lam, Q = np.linalg.eig(T)
    pick = lam.real < 0 if kind == "flip" else lam.real > 0
    T2 = Q @ np.diag(np.where(pick, -lam.real + 1j * lam.imag, lam)) @ np.linalg.inv(Q)
    if np.abs(T2.imag).max() > 1e-8 * np.abs(T2.real).max():
        raise RuntimeError("the turned map is not real")
    return T2.real


def edit_of(U: np.ndarray, delta: np.ndarray):
    """(left, right) float32 for K' - K = U delta U^T."""
    import torch
    return torch.from_numpy((U @ delta).astype(np.float32)), torch.from_numpy(U.T.copy().astype(np.float32))


def main() -> None:
    import torch
    torch.set_num_threads(8)
    model = load()
    fw = Forward(model)
    ids = probe()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"u4_{STEP}.json"
    code = fingerprint(__file__)
    old = load_record(path, expect={"code": code})
    rec = {"code": code, "cells": {}} if old is None else old
    rec.pop("_populated", None)
    theirs = json.loads(THEIRS.read_text())["steps"][str(STEP)]
    with torch.no_grad():
        xs = fw.states(ids)
        mine = fw.logits(xs[0], 0)
        lib = model(ids, output_attentions=False).logits
        rec["known"] = {"max_logit_gap_to_library": float((mine - lib).abs().max()),
                        "base_G": gain(mine, ids), "their_base_G": theirs["base_G"]}
        print(rec["known"], flush=True)
        if rec["known"]["max_logit_gap_to_library"] > 1e-2 or abs(rec["known"]["base_G"] - theirs["base_G"]) > 1e-3:
            raise RuntimeError("the forward is not the model's")
        del mine, lib
        for l in range(len(model.gpt_neox.layers)):
            parts = [head_parts(fw, l, h) for h in range(fw.H)]
            for kind in ("flip", "mirror"):
                name = f"{kind}_L{l}"
                if name in rec["cells"]:
                    continue
                t0 = time.time()
                deltas = [turned(T, kind) - T for U, T in parts]
                G = gain(fw.logits(xs[l], l, {h: edit_of(U, deltas[h]) for h, (U, T) in enumerate(parts)}), ids)
                rng = np.random.default_rng([1228, l, kind == "mirror"])
                ctl = []
                for _ in range(N_CTL):
                    edit = {}
                    for h, (U, T) in enumerate(parts):
                        X = rng.standard_normal(T.shape)
                        X -= (X * T).sum() / (T * T).sum() * T            # orthogonal to K's part in the span
                        edit[h] = edit_of(U, X * np.linalg.norm(deltas[h]) / np.linalg.norm(X))
                    ctl.append(gain(fw.logits(xs[l], l, edit), ids))
                was = theirs["cells"][f"{'t' if kind == 'flip' else 'm'}_L{l}"]
                rec["cells"][name] = {"G": G, "ctl": ctl, "specific": bool(G < min(ctl)),
                                      "their_specific": was["specific"], "their_G": was["G"]["value"]}
                write_record(path, rec, require=("cells",), allow_constant={"cells": "a first record holds one cell"})
                print(name, round(G, 4), round(min(ctl), 4), rec["cells"][name]["specific"], was["specific"],
                      "gap", f"{abs(G - was['G']['value']):.1e}", f"{time.time() - t0:.0f}s", flush=True)
    c = rec["cells"]
    rec["summary"] = {k: {"specific": sorted(int(n.split("L")[1]) for n, v in c.items()
                                             if n.startswith(k) and v["specific"]),
                          "theirs": sorted(int(n.split("L")[1]) for n, v in c.items()
                                           if n.startswith(k) and v["their_specific"])}
                      for k in ("flip", "mirror")}
    rec["summary"]["max_G_gap"] = max(abs(v["G"] - v["their_G"]) for v in c.values())
    write_record(path, rec, require=("cells", "summary"))
    print(json.dumps(rec["summary"]))


if __name__ == "__main__":
    main()
