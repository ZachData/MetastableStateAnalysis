"""X20e, beside and post hoc (`/challenge-pr` on #488, findings 2 and 3): the pair's distance rate, and references for R.

(2) A's term in d⟨x̂_i, x̂_k⟩ is a cross term; whether a pair closes also needs each token's own term. The distance
rate D_B(i, k) = d‖x̂_i − x̂_k‖² = 2⟨x̂_i − x̂_k, B(ŷ_i − ŷ_k)⟩ has both, and it is unchanged by centring the cloud across
tokens (the mean cancels in a difference), as C5's centred parting is read. D_A > 0: A moves the pair apart.
(3) R = ‖a‖/‖s‖ on its own has no reference: here R for every head of the members' layers (5, 7, 8, 12) and at step 0.

    METS_DATA=<main>/data HF_HOME=<main>/data/hf python -m trackC_writeup.x21e_beside      # GPU forward, ≈ 3 min

Post hoc, description. The frozen X20e reading (`x21e.py`) is unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from core.records import write_record
from trackC_writeup import x21e as xe

STEPS = (0, 512, 1000, 2000, 4000)
REF_STEPS = (0, 1000, 4000)


def dist_rates(Xh: np.ndarray, Yh: np.ndarray, B: np.ndarray, i, k) -> np.ndarray:
    """D_B for pairs (i, k): 2⟨x̂_i − x̂_k, B(ŷ_i − ŷ_k)⟩."""
    dx, dy = Xh[i] - Xh[k], Yh[i] - Yh[k]
    return 2 * np.sum(dx * (dy @ B.T), axis=1)


def pair_dist_stats(Xh, P, M, si, sk) -> dict:
    Yh = P @ Xh
    S, A = xe.sym_anti(M)
    dS, dA = dist_rates(Xh, Yh, S, si, sk), dist_rates(Xh, Yh, A, si, sk)
    full = dist_rates(Xh, Yh, M, si, sk)
    k1 = float(np.linalg.norm(dS + dA - full) / max(np.linalg.norm(full), 1e-300))
    sc = max(float(np.mean(np.abs(dS))), 1e-300)
    return {"m_dist_A": float(np.mean(dA) / sc), "m_dist_S": float(np.mean(dS) / sc),
            "frac_A_apart": float(np.mean(dA > 0)), "frac_net_apart": float(np.mean(dS + dA > 0)),
            "r_dist": float(np.linalg.norm(dA) / max(np.linalg.norm(dS), 1e-300)), "K1": k1, "n": int(len(si))}


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    from core.config import PROMPTS
    from core.models import from_pretrained_eager
    from trackA_force.a1a import V1
    from trackA_force.a5_seeds import MAX_TOKENS, TOKENIZER
    from trackB_circuit.b2a import parse_head
    from trackC_writeup.c10_u1 import path_of
    from trackC_writeup.c5_m1u import same_pairs
    from trackS_subspace.s2 import G2_MEMBERS
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise SystemExit("refusing: no CUDA device")
    dev = torch.device("cuda")
    members = [parse_head(m) for m in G2_MEMBERS[:4]]
    layers = sorted({l for l, _ in members})
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    ids = {p: tok(PROMPTS[p], truncation=True, max_length=MAX_TOKENS)["input_ids"] for p in V1}
    res = {"code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12], "post_hoc": True, "steps": {}}
    for step in STEPS:
        t0 = time.time()
        model = from_pretrained_eager(GPTNeoXForCausalLM, str(path_of(xe.RUN, step)), torch_dtype=torch.float32).eval()
        H = model.config.num_attention_heads
        heads = [(l, h) for l in layers for h in range(H)] if step in REF_STEPS else members
        maps = xe.member_maps(model, heads)
        eps = float(model.config.layer_norm_eps)
        model = model.to(dev)
        r_by_head = {f"L{l}H{h}": [] for l, h in heads}
        dist = {f"L{l}H{h}": [] for l, h in members}
        for p in V1:
            x = torch.tensor([ids[p]], device=dev)
            with torch.no_grad():
                o = model(x, output_hidden_states=True, output_attentions=True)
            si, sk, _ = same_pairs(np.asarray(ids[p]))
            for l in layers:
                Xh = xe.ln_hat(o.hidden_states[l][0].double().cpu().numpy(), eps)
                for (l2, h) in heads:
                    if l2 != l:
                        continue
                    P = o.attentions[l][0, h].double().cpu().numpy()
                    st = xe.head_stats(Xh, P, maps[(l, h)]["M"], si, sk)
                    r_by_head[f"L{l}H{h}"].append(st["r"])
                    if (l, h) in members:
                        ds = pair_dist_stats(Xh, P, maps[(l, h)]["M"], si, sk)
                        if ds["K1"] > xe.K_TOL:
                            raise SystemExit(f"refusing: distance split K1 {ds['K1']:.2e}")
                        dist[f"L{l}H{h}"].append(ds)
            del o
        del model
        torch.cuda.empty_cache()
        R_head = {k: float(np.median(v)) for k, v in r_by_head.items()}
        mem = [f"L{l}H{h}" for l, h in members]
        cells = [d for v in dist.values() for d in v]
        row = {"R_members": float(np.median([r for m in mem for r in r_by_head[m]])),
               "R_by_head": R_head,
               "dist": {k: float(np.median([d[k] for d in cells])) for k in ("m_dist_A", "m_dist_S", "frac_A_apart",
                                                                            "frac_net_apart", "r_dist")},
               "dist_by_member": {m: {k: float(np.median([d[k] for d in dist[m]])) for k in ("m_dist_A", "frac_A_apart")}
                                  for m in mem}}
        if step in REF_STEPS:
            for l in layers:
                others = [R_head[f"L{l}H{h}"] for h in range(H) if (l, h) not in members]
                row[f"layer{l}_others_R_median"] = float(np.median(others))
                row[f"layer{l}_others_R_range"] = [float(min(others)), float(max(others))]
        res["steps"][str(step)] = row
        print(f"step {step}: R_members {row['R_members']:.3f}; dist {json.dumps({k: round(v, 3) for k, v in row['dist'].items()})}"
              + "".join(f"; L{l} others {row[f'layer{l}_others_R_median']:.3f} {[round(x, 3) for x in row[f'layer{l}_others_R_range']]}"
                        for l in layers if f"layer{l}_others_R_median" in row) + f" ({time.time() - t0:.0f} s)", flush=True)
    res["n_steps"] = len(res["steps"])
    write_record(xe.OUT / "beside_dist_ref.json", res, require=["n_steps"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
