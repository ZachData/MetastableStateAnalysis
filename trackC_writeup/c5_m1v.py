"""C5 M1v: which sublayer writes the parting of identical tokens (`design-C5m1v.md`, frozen before any output).

    HF_HOME=… python -m trackC_writeup.c5_m1v run --out <dir> --seeds 0   (and --seeds 1 4 with the HDD cache)
    python -m trackC_writeup.c5_m1v read --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from core.records import write_record
from trackA_force.a1a import DATA, REPO, V1
from trackA_force.a5_seeds import MAX_TOKENS, TOKENIZER, repo_for
from trackC_writeup import c5_m1u as m1u

SEEDS = (0, 1, 4)
STEPS = (128, 512, 1000, 4000, 143000)
TS = (6, 12, 23)
L = 24
SHARE_BAR = 0.65          # placed, not calibrated (design "Statistics")
K3_TOL = 1e-5            # placed from float32 arithmetic (design revision note)
FAINT = 1e-2              # placed: below this Σ|d_23|² / mean |h|² per pair the sentence is "not read"
M1U = DATA / "trackC" / "c5m1u" / "2026-12-13"


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1v.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


def decompose(hs, A, Mm, iu, ju, ts=TS) -> dict:
    """The exact shares (design "The decomposition"). hs: list of L+1 (n, d) float64 tensors; A, Mm: lists of L (n, d) sublayer outputs.
    Returns per t: per-layer sums over pairs of <d_t, A_l>, <d_t, M_l>, the sum of |d_t|², and per-pair attention shares."""
    import torch
    out = {}
    for t in ts:
        d = hs[t][iu] - hs[t][ju]                                     # (pairs, d)
        sa = torch.stack([(d * (A[l][iu] - A[l][ju])).sum(1) for l in range(t)])     # (t, pairs)
        sm = torch.stack([(d * (Mm[l][iu] - Mm[l][ju])).sum(1) for l in range(t)])
        d2 = (d * d).sum(1)
        pa = sa.sum(0) / d2.clamp_min(1e-300)
        out[str(t)] = {"A_by_layer": sa.sum(1).tolist(), "M_by_layer": sm.sum(1).tolist(), "d2": float(d2.sum()),
                       "n_pairs": int(len(iu)), "frac_pairs_attn_gt_half": float((pa > 0.5).double().mean()),
                       "share_sum_err": float((sa.sum(0) + sm.sum(0) - d2).abs().max() / d2.mean().clamp_min(1e-300)),
                       "share_sum_err_scaled": float(((sa.sum(0) + sm.sum(0) - d2).abs() / (d2.sqrt() * (0.5 * ((hs[t][iu] ** 2).sum(1) + (hs[t][ju] ** 2).sum(1))).sqrt()).clamp_min(1e-300)).max()),
                       "mean_h2": float(0.5 * ((hs[t][iu] ** 2).sum(1) + (hs[t][ju] ** 2).sum(1)).mean())}
    return out


def one_pass(model, tok, prompt: str, device) -> dict:
    import torch
    from core.config import PROMPTS
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    iu, ju, _ = m1u.same_pairs(ids)
    A, Mo = [None] * L, [None] * L
    hooks = []
    for l, layer in enumerate(model.gpt_neox.layers):
        def ha(mod, inp, out, l=l):
            A[l] = (out[0] if isinstance(out, tuple) else out)[0].detach().double()
        def hm(mod, inp, out, l=l):
            Mo[l] = (out[0] if isinstance(out, tuple) else out)[0].detach().double() if out.dim() == 3 else out.detach().double()
        hooks += [layer.attention.register_forward_hook(ha), layer.mlp.register_forward_hook(hm)]
    try:
        with torch.no_grad():
            o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    finally:
        for h in hooks:
            h.remove()
    hs = [h[0].detach().double() for h in o.hidden_states]
    iu_t, ju_t = (torch.as_tensor(x, device=device) for x in (iu, ju))
    rec = {"prompt": prompt, "n": len(ids), "ids": ids, "i": iu.tolist(), "j": ju.tolist(), "decomp": decompose(hs, A, Mo, iu_t, ju_t)}
    # K2: h_{l+1} - h_l = a_l + m_l for l <= 22
    rec["k2_rel"] = max(float(((hs[l + 1] - hs[l]) - (A[l] + Mo[l])).abs().max() / hs[l + 1].abs().max()) for l in range(L - 1))
    # K1: the cosine of the pair at states 1..23 (the same pairs as C5 M1u's raw G)
    rec["cos_raw"] = [(torch.nn.functional.normalize(hs[t], dim=-1)[iu_t] * torch.nn.functional.normalize(hs[t], dim=-1)[ju_t]).sum(1).float().cpu().tolist() for t in range(1, L)]
    # K4: M_0 for the pair
    rec["m0_max_rel"] = float((Mo[0][iu_t] - Mo[0][ju_t]).abs().max() / Mo[0].abs().max())
    return rec


def check_populated(rec: dict) -> None:
    if not len(rec["i"]):
        raise Refused(f"{rec.get('prompt')}: no pairs")
    for t in TS:
        c = rec["decomp"][str(t)]
        v = np.asarray(c["A_by_layer"] + c["M_by_layer"] + [c["d2"]], float)
        if len(c["A_by_layer"]) != t or not np.all(np.isfinite(v)) or c["d2"] <= 0:
            raise Refused(f"{rec.get('seed')} {rec.get('step')} {rec.get('prompt')}: decomposition at t={t}")


def run(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    from core.models import from_pretrained_eager
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise SystemExit("refusing: no CUDA device (the passes are the GPU's)")
    device = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1v.md", "code": code_sha(), "seeds": list(SEEDS), "steps": list(STEPS), "ts": list(TS),
                 "prompts": list(V1), "dtype": "float32 model, float64 accumulation", "tf32": False, "hf_home": os.environ.get("HF_HOME", "")}, require=["steps"])
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    t0, first = time.time(), True
    for seed in a.seeds:
        (out / f"seed{seed}" / "records").mkdir(parents=True, exist_ok=True)
        for step in STEPS:
            todo = [p for p in V1 if not rec_path(out, seed, step, p).exists()]
            if not todo:
                continue
            model = from_pretrained_eager(GPTNeoXForCausalLM, repo_for(seed), revision=f"step{step}", torch_dtype=torch.float32).to(device).eval()
            if not model.config.use_parallel_residual:
                raise Refused("the decomposition is the parallel-residual one")
            for p in todo:
                rec = one_pass(model, tok, p, device)
                rec.update(seed=seed, step=step, code=code_sha())
                check_populated(rec)
                write_record(rec_path(out, seed, step, p), rec, require=["decomp"], indent=None)
                if first:
                    c = rec["decomp"]["23"]
                    print(f"first record populated: seed {seed} step {step} {p} pairs {c['n_pairs']} t=23 attention share {sum(c['A_by_layer']) / c['d2']:.3f} MLP {sum(c['M_by_layer']) / c['d2']:.3f} "
                          f"K2 rel {rec['k2_rel']:.2e} M0 rel {rec['m0_max_rel']:.2e}", flush=True)
                    first = False
            del model
            torch.cuda.empty_cache()
        print(f"seed {seed} done ({time.time() - t0:.0f} s)", flush=True)
    return 0


def load(out: Path) -> dict:
    M = {}
    for seed in SEEDS:
        for s in STEPS:
            for p in V1:
                f = rec_path(out, seed, s, p)
                if not f.exists():
                    raise Refused(f"{f}: missing")
                r = json.loads(f.read_text())
                check_populated(r)
                M[(seed, s, p)] = r
    return M


def known_answers(M: dict) -> dict:
    k1, k2, k3, k4 = 0.0, 0.0, 0.0, 0.0
    for (seed, s, p), r in M.items():
        ref = json.loads(m1u.rec_path(M1U, seed, s, p).read_text())
        if ref["i"] != r["i"] or ref["j"] != r["j"]:
            raise Refused(f"{seed} {s} {p}: pair set differs from C5 M1u's")
        G = np.asarray(ref["G_raw"])[1:L]                                   # states 1..23
        k1 = max(k1, float(np.abs(G - np.asarray(r["cos_raw"])).max()))
        k2 = max(k2, r["k2_rel"])
        k4 = max(k4, r["m0_max_rel"])
        for t in TS:
            k3 = max(k3, r["decomp"][str(t)]["share_sum_err_scaled"])
    if k1 > 1e-5 or k2 > 1e-4 or k3 > K3_TOL or k4 > 1e-5:
        raise Refused(f"known answers fail: K1 {k1:.2e} (tol 1e-5), K2 {k2:.2e} (1e-4), K3 {k3:.2e} (1e-5, scaled), K4 {k4:.2e} (1e-5)")
    return {"K1_cos_vs_c5m1u_worst": k1, "K2_residual_update_rel_worst": k2, "K3_share_sum_worst": k3, "K4_layer0_mlp_rel_worst": k4}


def label(sa: float, sm: float) -> str:
    return "attention writes it" if sa >= SHARE_BAR else ("the MLPs write it" if sm >= SHARE_BAR else "both")


def sentence(labels: list) -> str:
    if all(l == "not read" for l in labels):
        return "not read"
    for lab in dict.fromkeys(labels):
        if lab != "not read" and sum(x == lab for x in labels) >= 2:
            return lab
    return "mixed"


def cell(M: dict, seed: int, step: int) -> dict:
    out = {}
    for t in TS:
        A = np.zeros(t)
        Mm = np.zeros(t)
        d2, npairs, fr, h2 = 0.0, 0, 0.0, 0.0
        for p in V1:
            c = M[(seed, step, p)]["decomp"][str(t)]
            A += np.asarray(c["A_by_layer"])
            Mm += np.asarray(c["M_by_layer"])
            d2 += c["d2"]
            npairs += c["n_pairs"]
            fr += c["frac_pairs_attn_gt_half"] * c["n_pairs"]
            h2 += c["mean_h2"] * c["n_pairs"]
        out[str(t)] = {"attn_share": float(A.sum() / d2), "mlp_share": float(Mm.sum() / d2), "frac_pairs_attn_gt_half": fr / npairs,
                       "d2_per_pair_over_h2": d2 / h2, "attn_by_layer": (A / d2).tolist(), "mlp_by_layer": (Mm / d2).tolist()}
    c23 = out["23"]
    out["label_t23"] = "not read" if c23["d2_per_pair_over_h2"] < FAINT else label(c23["attn_share"], c23["mlp_share"])
    return out


def read(a) -> int:
    out = Path(a.out)
    M = load(out)
    ka = known_answers(M)
    res = {"known_answers": ka, "code": code_sha(), "cells": {}, "sentences": {}}
    for s in STEPS:
        cs = {str(sd): cell(M, sd, s) for sd in SEEDS}
        res["cells"][str(s)] = cs
        res["sentences"][str(s)] = sentence([c["label_t23"] for c in cs.values()])
    res["populated_check"] = res["cells"]["512"]["0"]["23"]["attn_by_layer"]
    write_record(out / "results.json", res, require=["populated_check"])
    print(json.dumps(ka))
    for s, v in res["sentences"].items():
        print("SENT step", s, v)
    for s, cs in res["cells"].items():
        for sd, c in cs.items():
            print("step", s, "seed", sd, " ".join(f"t{t}: A {c[str(t)]['attn_share']:.2f} M {c[str(t)]['mlp_share']:.2f}" for t in TS),
                  "| frac pairs attn>0.5 (t23) %.2f" % c["23"]["frac_pairs_attn_gt_half"], "| |d|²/|h|² %.2e" % c["23"]["d2_per_pair_over_h2"], c["label_t23"])
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS), help="run only: which seeds to pass (read reads all of SEEDS)")
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
