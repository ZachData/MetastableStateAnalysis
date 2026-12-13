"""C5 M1w: is early attention (or MLP) necessary for identical tokens to part? A group-mean patch (`design-C5m1w.md`, frozen before any output).

    HF_HOME=… python -m trackC_writeup.c5_m1w run --out <dir> --seeds 0   (and --seeds 1 4 with the HDD cache)
    python -m trackC_writeup.c5_m1w read --out <dir>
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
from trackC_writeup import c2_aniso
from trackC_writeup import c5_m1u as m1u

SEEDS = (0, 1, 4)
STEPS = (512, 1000, 4000)
KS = (3, 6, 12)
ARMS = ("A", "M")
FRAMES = ("raw", "cen")
TS = (6, 12, 24)
L = 24
R_NEC, R_NOT = 0.5, 0.1          # placed, not calibrated (design "Statistics")
M1U = DATA / "trackC" / "c5m1u" / "2026-12-13"


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1w.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


def group_matrix(ids, identity: bool = False) -> np.ndarray:
    """(n, n) averaging matrix: members (positions ≥ 1 of an id with ≥ 2 such positions) take the group mean, every other row is kept."""
    n = len(ids)
    P = np.eye(n, dtype=np.float32)
    if identity:
        return P
    ids = np.asarray(ids)
    for v in np.unique(ids[1:]):
        pos = np.where(ids == v)[0]
        pos = pos[pos >= 1]
        if len(pos) >= 2:
            for a in pos:
                P[a, :] = 0.0
                P[a, pos] = 1.0 / len(pos)
    return P


def pair_cos(hs, iu, ju, frames=FRAMES, states=range(1, L + 1)) -> dict:
    """The pairs' cosines at the given states in both frames (the cloud's own centring for 'cen'), as C5 M1u's."""
    import torch
    from core.models import layernorm_to_sphere
    out = {fr: {} for fr in frames}
    for t in states:
        U = layernorm_to_sphere(hs[t].to(torch.float32)).cpu().numpy()
        out["raw"][t] = (U[iu] * U[ju]).sum(1).astype(np.float64) if "raw" in frames else None
        if "cen" in frames:
            C = c2_aniso.centred(U)
            out["cen"][t] = (C[iu] * C[ju]).sum(1)
    return out


def run_one(model, enc, device, P, arm, K, ids):
    """One forward pass with the patch (arm A / M, layers < K) or none (arm None); returns the hidden states (list of (n, d) float32 on device)."""
    import torch
    hooks = []
    if arm is not None:
        Pt = torch.as_tensor(P, device=device)
        for l, layer in enumerate(model.gpt_neox.layers):
            if l >= K:
                break
            if arm == "A":
                def ha(mod, inp, out, Pt=Pt):
                    o = out[0] if isinstance(out, tuple) else out
                    new = torch.einsum("ij,bjd->bid", Pt, o)
                    return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
                hooks.append(layer.attention.register_forward_hook(ha))
            else:
                def hm(mod, inp, out, Pt=Pt):
                    return torch.einsum("ij,bjd->bid", Pt, out)
                hooks.append(layer.mlp.register_forward_hook(hm))
    try:
        with torch.no_grad():
            o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    finally:
        for h in hooks:
            h.remove()
    return [h[0].detach() for h in o.hidden_states]


def one_pass(model, tok, prompt: str, device) -> dict:
    import torch
    from core.config import PROMPTS
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    iu, ju, _ = m1u.same_pairs(ids)
    Pg, Pi = group_matrix(ids), group_matrix(ids, identity=True)
    base = run_one(model, enc, device, None, None, 0, ids)
    ident = run_one(model, enc, device, Pi, "A", L, ids)
    rec = {"prompt": prompt, "n": len(ids), "ids": ids, "i": iu.tolist(), "j": ju.tolist(),
           "k2_identity_max_abs": max(float((a - b).abs().max()) for a, b in zip(base, ident))}
    b = pair_cos(base, iu, ju)
    rec["base_raw_all"] = [b["raw"][t].tolist() for t in range(1, L + 1)]
    rec["base"] = {fr: {str(t): b[fr][t].tolist() for t in TS} for fr in FRAMES}
    rec["runs"] = {}
    for arm in ARMS:
        for K in KS:
            hs = run_one(model, enc, device, Pg, arm, K, ids)
            c = pair_cos(hs, iu, ju)
            run = {fr: {str(t): c[fr][t].tolist() for t in TS} for fr in FRAMES}
            run["min_raw_cos_upto_K"] = float(min(c["raw"][t].min() for t in range(1, K + 1))) if len(iu) else 1.0
            run["pos0_max_abs"] = max(float((x[0] - y[0]).abs().max()) for x, y in zip(hs, base))
            rec["runs"][f"{arm}{K}"] = run
    return rec


def check_populated(rec: dict) -> None:
    if not len(rec["i"]):
        raise Refused(f"{rec.get('prompt')}: no pairs")
    for key, run in [("base", rec["base"])] + [(k, v) for k, v in rec["runs"].items()]:
        for fr in FRAMES:
            for t in TS:
                a = np.asarray(run[fr][str(t)], float)
                if a.shape != (len(rec["i"]),) or not np.all(np.isfinite(a)) or np.abs(a).max() > 1 + 1e-5:
                    raise Refused(f"{rec.get('seed')} {rec.get('step')} {rec.get('prompt')} {key} {fr} {t}: {a.shape}")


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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1w.md", "code": code_sha(), "seeds": list(SEEDS), "steps": list(STEPS), "Ks": list(KS), "arms": list(ARMS),
                 "prompts": list(V1), "ts": list(TS), "dtype": "float32", "tf32": False, "hf_home": os.environ.get("HF_HOME", "")}, require=["steps"])
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    t0, first = time.time(), True
    for seed in a.seeds:
        (out / f"seed{seed}" / "records").mkdir(parents=True, exist_ok=True)
        for step in STEPS:
            todo = [p for p in V1 if not rec_path(out, seed, step, p).exists()]
            if not todo:
                continue
            model = from_pretrained_eager(GPTNeoXForCausalLM, repo_for(seed), revision=f"step{step}", torch_dtype=torch.float32).to(device).eval()
            for p in todo:
                rec = one_pass(model, tok, p, device)
                rec.update(seed=seed, step=step, code=code_sha())
                check_populated(rec)
                write_record(rec_path(out, seed, step, p), rec, require=["base"], indent=None)
                if first:
                    g = lambda r: float(np.median(r["cen"]["24"]))
                    print(f"first record populated: seed {seed} step {step} {p} pairs {len(rec['i'])} identity max|diff| {rec['k2_identity_max_abs']:.1e} centred median at 24: base {g(rec['base']):.3f} "
                          + " ".join(f"{k} {g(v):.3f}" for k, v in rec["runs"].items()), flush=True)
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
    k1, k2, k3, k4 = 0.0, 0.0, 1.0, 0.0
    for (seed, s, p), r in M.items():
        ref = json.loads(m1u.rec_path(M1U, seed, s, p).read_text())
        if ref["i"] != r["i"] or ref["j"] != r["j"]:
            raise Refused(f"{seed} {s} {p}: pair set differs from C5 M1u's")
        G = np.asarray(ref["G_raw"])[1:L + 1]
        k1 = max(k1, float(np.abs(G - np.asarray(r["base_raw_all"])).max()))
        k2 = max(k2, r["k2_identity_max_abs"])
        for K in KS:
            k3 = min(k3, r["runs"][f"A{K}"]["min_raw_cos_upto_K"])
        for run in r["runs"].values():
            k4 = max(k4, run["pos0_max_abs"])
    if k1 > 1e-5 or k2 > 0 or k3 < 1 - 1e-5 or k4 > 0:
        raise Refused(f"known answers fail: K1 {k1:.2e} (tol 1e-5), K2 identity patch max|diff| {k2:.2e} (must be 0), K3 min pair cosine up to K {k3:.7f} (≥ 1 − 1e-5), K4 position-0 diff {k4:.2e} (must be 0)")
    return {"K1_baseline_cos_vs_c5m1u_worst": k1, "K2_identity_patch_max_abs": k2, "K3_arm_A_min_cos_upto_K": k3, "K4_position0_max_abs": k4}


def label(R: float) -> str:
    return "necessary" if R >= R_NEC else ("not necessary" if R < R_NOT else "partly")


def sentence(labels: list) -> str:
    for lab in dict.fromkeys(labels):
        if sum(x == lab for x in labels) >= 2:
            return lab
    return "mixed"


def cell(M: dict, seed: int, step: int) -> dict:
    out = {}
    for fr in FRAMES:
        base = {t: np.concatenate([np.asarray(M[(seed, step, p)]["base"][fr][str(t)]) for p in V1]) for t in TS}
        out[fr] = {"base_median": {str(t): float(np.median(base[t])) for t in TS}}
        for key in [f"{a}{K}" for a in ARMS for K in KS]:
            g = {t: np.concatenate([np.asarray(M[(seed, step, p)]["runs"][key][fr][str(t)]) for p in V1]) for t in TS}
            med = {str(t): float(np.median(g[t])) for t in TS}
            bm = float(np.median(base[24]))
            R = (med["24"] - bm) / max(1.0 - bm, 1e-12)
            out[fr][key] = {"median": med, "R": R, "label": label(R)}
    return out


def read(a) -> int:
    out = Path(a.out)
    M = load(out)
    ka = known_answers(M)
    res = {"known_answers": ka, "code": code_sha(), "cells": {}, "sentences": {}}
    for s in STEPS:
        cs = {str(sd): cell(M, sd, s) for sd in SEEDS}
        res["cells"][str(s)] = cs
        for key in [f"{a_}{K}" for a_ in ARMS for K in KS]:
            res["sentences"][f"step{s}_{key}"] = sentence([cs[str(sd)]["cen"][key]["label"] for sd in SEEDS])
    res["populated_check"] = [res["cells"]["512"]["0"]["cen"]["A6"]["median"]["24"], res["cells"]["1000"]["0"]["cen"]["A6"]["median"]["24"], res["cells"]["4000"]["0"]["cen"]["A6"]["median"]["24"]]
    write_record(out / "results.json", res, require=["populated_check"])
    print(json.dumps(ka))
    for k, v in res["sentences"].items():
        print("SENT", k, v)
    for s, cs in res["cells"].items():
        for sd, c in cs.items():
            for fr in FRAMES:
                print("step", s, "seed", sd, fr, "base@24 %.3f" % c[fr]["base_median"]["24"], " ".join(f"{k}: {c[fr][k]['median']['24']:.2f} (R {c[fr][k]['R']:.2f})" for k in c[fr] if k != "base_median"))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS), help="run only: which seeds to pass (read reads all of SEEDS)")
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
