"""X20e (thread X21): A's part of the pair rate on real activations (`design-X21.md` "X20e", frozen before any output).

    METS_DATA=<main>/data HF_HOME=<main>/data/hf python -m trackC_writeup.x21e run    # GPU forward, float64 statistics
    METS_DATA=<main>/data python -m trackC_writeup.x21e read

For the four 7d members of pythia-410m seed 0 at steps 512, 1000, 2000 (4000 beside), on A1a's 7 v1 prompts: the
head's linearised write M ŷ_i (M = Q K Qᵀ, S2's frame; ŷ_i = Σ_j P_ij x̂_j, x̂ the layer input LayerNorm-normalised
without gain or bias) split into S's and A's parts of the pair rate d⟨x̂_i, x̂_k⟩. Tier 1, description.

NUMERICS: the forward in float32 on the GPU (eager attention, TF32 off); every statistic float64 on the CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from core.records import write_record

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("METS_DATA", REPO / "data"))
OUT = DATA / "trackC" / "x21" / "2026-12-18-e"
RUN = "pythia-410m"
STEPS = (512, 1000, 2000, 4000)
READ_STEP = 1000
SMALL, LARGE = 0.2, 0.5                    # placed (design): R's bands
K_TOL = 1e-10                              # placed (design): K1–K3 relative
N_BOOT = 2000


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/x21e.py").read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- pure parts (tested)

def ln_hat(X: np.ndarray, eps: float) -> np.ndarray:
    Xc = X - X.mean(1, keepdims=True)
    return Xc / np.sqrt((Xc ** 2).mean(1, keepdims=True) + eps)


def sym_anti(M: np.ndarray):
    return (M + M.T) / 2, (M - M.T) / 2


def pair_rates(Xh: np.ndarray, Yh: np.ndarray, B: np.ndarray) -> np.ndarray:
    """R[i, k] = ⟨x̂_k, B ŷ_i⟩ + ⟨x̂_i, B ŷ_k⟩."""
    G = (Yh @ B.T) @ Xh.T
    return G + G.T


def upper(n: int):
    iu, ku = np.triu_indices(n, 1)
    keep = iu >= 1
    return iu[keep], ku[keep]


def head_stats(Xh: np.ndarray, P: np.ndarray, M: np.ndarray, same_i, same_k) -> Dict:
    Yh = P @ Xh
    S, A = sym_anti(M)
    s, a, full = pair_rates(Xh, Yh, S), pair_rates(Xh, Yh, A), pair_rates(Xh, Yh, M)
    iu, ku = upper(Xh.shape[0])
    sv, av = s[iu, ku], a[iu, ku]
    ns = float(np.linalg.norm(sv))
    k1 = float(np.linalg.norm(sv + av - full[iu, ku]) / max(ns, 1e-300))
    a0 = pair_rates(Xh, Xh, A)[iu, ku]
    k2 = float(np.linalg.norm(a0) / max(ns, 1e-300))
    ss, sa = s[same_i, same_k], a[same_i, same_k]
    cos = np.sum(Yh * Xh, 1) / np.maximum(np.linalg.norm(Yh, axis=1) * np.linalg.norm(Xh, axis=1), 1e-300)
    di, da = np.diag(s)[1:], np.diag(a)[1:]
    return {"r": float(np.linalg.norm(av) / max(ns, 1e-300)),
            "r_same": float(np.linalg.norm(sa) / max(np.linalg.norm(ss), 1e-300)) if len(ss) else None,
            "m_same": float(np.mean(sa) / max(np.mean(np.abs(ss)), 1e-300)) if len(ss) else None,
            "n_same": int(len(ss)), "self_weight_median": float(np.median(np.diag(P)[1:])),
            "cos_context_median": float(np.median(cos[1:])),
            "diag_ratio": float(np.linalg.norm(da) / max(np.linalg.norm(di), 1e-300)), "K1": k1, "K2": k2}


def label(R: float) -> str:
    return "A's part is small" if R < SMALL else "comparable" if R > LARGE else "intermediate"


def boot_median_by_prompt(vals: Dict[str, Sequence[float]], seed: int, n: int = N_BOOT):
    """Percentile interval of the median over (member, prompt) values, prompts resampled."""
    rng = np.random.default_rng(seed)
    keys = sorted(vals)
    out = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys), replace=True)
        out.append(np.median(np.concatenate([np.asarray(vals[keys[j]], float) for j in pick])))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


# ---------------------------------------------------------------- the pass

def member_maps(model, members) -> Dict:
    from trackC_writeup.x19a import head_factors
    from trackS_subspace.s2 import head_frame
    out = {}
    H = model.config.num_attention_heads
    for (l, h) in members:
        hf, g = head_factors(model.gpt_neox.layers[l], H)
        O, V = hf[h]
        f = head_frame(O, V, g)
        M = f["Q"] @ f["K"] @ f["Q"].T
        d = O.shape[0]
        Pi = np.eye(d) - np.ones((d, d)) / d
        direct = Pi @ O @ V @ np.diag(g) @ Pi
        k3 = float(np.linalg.norm(M - direct) / np.linalg.norm(direct))
        if k3 > K_TOL:
            raise Refused(f"K3: L{l}H{h} frame differs by {k3:.2e}")
        out[(l, h)] = {"M": M, "K3": k3}
    return out


def run(a) -> int:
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
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise SystemExit("refusing: no CUDA device")
    dev = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    members = [parse_head(m) for m in G2_MEMBERS[:4]]
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    ids = {p: tok(PROMPTS[p], truncation=True, max_length=MAX_TOKENS)["input_ids"] for p in V1}
    for step in STEPS:
        f_out = out / f"step{step}.json"
        if f_out.exists():
            continue
        t0 = time.time()
        model = from_pretrained_eager(GPTNeoXForCausalLM, str(path_of(RUN, step)), torch_dtype=torch.float32).eval()
        maps = member_maps(model, members)
        eps = float(model.config.layer_norm_eps)
        model = model.to(dev)
        rec = {"step": step, "code": code_sha(), "cells": {}}
        for p in V1:
            x = torch.tensor([ids[p]], device=dev)
            with torch.no_grad():
                o = model(x, output_hidden_states=True, output_attentions=True)
            si, sk, _ = same_pairs(np.asarray(ids[p]))
            for (l, h) in members:
                X = o.hidden_states[l][0].double().cpu().numpy()
                P = o.attentions[l][0, h].double().cpu().numpy()
                st = head_stats(ln_hat(X, eps), P, maps[(l, h)]["M"], si, sk)
                if st["K1"] > K_TOL or st["K2"] > K_TOL:
                    raise Refused(f"step {step} {p} L{l}H{h}: K1 {st['K1']:.2e} K2 {st['K2']:.2e}")
                rec["cells"][f"L{l}H{h}|{p}"] = st
            del o
        del model
        torch.cuda.empty_cache()
        rs = [c["r"] for c in rec["cells"].values()]
        rec["R"] = float(np.median(rs))
        rec["label"] = label(rec["R"])
        rec["K3"] = {f"L{l}H{h}": maps[(l, h)]["K3"] for (l, h) in members}
        rec["r_all"] = rs
        write_record(f_out, rec, require=["r_all"], indent=None)
        print(f"step {step}: R {rec['R']:.3f} ({rec['label']}); first cell {json.dumps(next(iter(rec['cells'].values())))} "
              f"({time.time() - t0:.0f} s)", flush=True)
    return 0


def read(a) -> int:
    from trackB_circuit.b2a import seed_for
    out = Path(a.out)
    res = {"code": code_sha(), "design": "trackC_writeup/design-X21.md \"X20e\"", "steps": {}}
    for step in STEPS:
        r = json.loads((out / f"step{step}.json").read_text())
        if r["code"] != code_sha():
            raise Refused(f"step {step} written by {r['code']}")
        by_prompt: Dict[str, list] = {}
        same: Dict[str, list] = {}
        for key, c in r["cells"].items():
            m, p = key.split("|")
            if c["m_same"] is not None:
                by_prompt.setdefault(p, []).append(c["m_same"])
            same.setdefault(p, []).append(c["r_same"])
        ms = [v for vs in by_prompt.values() for v in vs]
        ci = boot_median_by_prompt(by_prompt, seed_for("X21", "e", step))
        per_member = {}
        for key, c in r["cells"].items():
            per_member.setdefault(key.split("|")[0], []).append(c["r"])
        res["steps"][str(step)] = {
            "R": r["R"], "label": r["label"],
            "R_by_member": {m: float(np.median(v)) for m, v in per_member.items()},
            "beside_R_same": float(np.median([v for vs in same.values() for v in vs if v is not None])),
            "beside_m_same_median": float(np.median(ms)), "beside_m_same_ci": ci,
            "beside_parts_same_id": bool(ci[1] < 0),
            "beside_self_weight_median": float(np.median([c["self_weight_median"] for c in r["cells"].values()])),
            "beside_cos_context_median": float(np.median([c["cos_context_median"] for c in r["cells"].values()])),
            "beside_diag_ratio_median": float(np.median([c["diag_ratio"] for c in r["cells"].values()]))}
    res["reading"] = res["steps"][str(READ_STEP)]["label"]
    res["R_flat"] = [res["steps"][str(s)]["R"] for s in STEPS]
    write_record(out / "readings.json", res, require=["R_flat"])
    print("READING (step 1000):", res["reading"])
    for s, x in res["steps"].items():
        print(s, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items() if k != "R_by_member"}),
              json.dumps({m: round(v, 3) for m, v in x["R_by_member"].items()}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    return {"run": run, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
