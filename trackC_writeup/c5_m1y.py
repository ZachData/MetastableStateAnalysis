"""C5 M1y: a causal, windowed patch of identical tokens' attention / MLP outputs (`design-C5m1y.md`, frozen before any code or output).

    HF_HOME=… python -m trackC_writeup.c5_m1y run --out <dir> --seeds 0   (and --seeds 1 4 with the HDD cache)
    python -m trackC_writeup.c5_m1y read --out <dir>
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
from trackC_writeup import c5_m1w as m1w

SEEDS = (0, 1, 4)
STEPS = (512, 1000, 4000)
WIN = {"A": [(0, 3), (3, 6), (0, 6), (6, 12), (12, 24)], "M": [(0, 6), (6, 12), (12, 24), (6, 24)]}
KEYS = [f"{a}{lo}-{hi}" for a in ("A", "M") for lo, hi in WIN[a]]
FRAMES = ("raw", "cen")
TS = (6, 12, 24)
L = 24
R_NEC, R_NOT = 0.5, 0.1          # placed, not calibrated (as C5 M1w's)
M1U = DATA / "trackC" / "c5m1u" / "2026-12-13"


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1y.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


def groups_of(ids) -> list:
    """Positions ≥ 1 sharing an id, for ids with ≥ 2 such positions; each sorted ascending."""
    ids = np.asarray(ids)
    out = []
    for v in np.unique(ids[1:]):
        pos = np.where(ids == v)[0]
        pos = pos[pos >= 1]
        if len(pos) >= 2:
            out.append(pos)
    return out


def first_member_matrix(ids) -> np.ndarray:
    """(n, n): every member but the first of a group takes the FIRST member's row (causal: it reads only earlier positions); every other row is kept."""
    n = len(ids)
    P = np.eye(n, dtype=np.float32)
    for pos in groups_of(ids):
        for a in pos[1:]:
            P[a, :] = 0.0
            P[a, pos[0]] = 1.0
    return P


def member_index(ids) -> tuple:
    gs = groups_of(ids)
    mem = np.array([a for pos in gs for a in pos[1:]], int)
    first = np.array([pos[0] for pos in gs for _ in pos[1:]], int)
    return mem, first


def centred_with_mean(U: np.ndarray, mu: np.ndarray) -> np.ndarray:
    V = np.asarray(U, np.float64) - mu
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def pair_cos(hs, iu, ju, base_mu=None, states=range(1, L + 1)) -> tuple:
    """(raw cosines dict, centred cosines dict, per-state mean of the unit rows). The centred frame subtracts `base_mu[t]` if given, else the cloud's own mean."""
    import torch
    from core.models import layernorm_to_sphere
    raw, cen, mus = {}, {}, {}
    for t in states:
        U = layernorm_to_sphere(hs[t].to(torch.float32)).cpu().numpy()
        raw[t] = (U[iu] * U[ju]).sum(1).astype(np.float64)
        mu = U.astype(np.float64).mean(0, keepdims=True) if base_mu is None else base_mu[t]
        mus[t] = mu
        C = centred_with_mean(U, mu)
        cen[t] = (C[iu] * C[ju]).sum(1)
    return raw, cen, mus


def run_patched(model, enc, device, P, arm, window, mem=None, first=None, capture=None):
    """One forward pass; hooks on the layers of `window` replace the arm's output by P @ output. `capture` (a list) receives, per hooked layer, the largest
    |member output − first member's output| AFTER the patch (a hook registered after the patch sees its result)."""
    import torch
    hooks = []
    if arm is not None:
        Pt = torch.as_tensor(P, device=device)
        memt = torch.as_tensor(mem, device=device) if mem is not None else None
        firstt = torch.as_tensor(first, device=device) if first is not None else None
        lo, hi = window
        for l in range(lo, hi):
            layer = model.gpt_neox.layers[l]
            mod = layer.attention if arm == "A" else layer.mlp

            def patch(m, inp, out, Pt=Pt):
                o = out[0] if isinstance(out, tuple) else out
                new = torch.einsum("ij,bjd->bid", Pt, o)
                return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
            hooks.append(mod.register_forward_hook(patch))
            if capture is not None and memt is not None and len(memt):
                def cap(m, inp, out, memt=memt, firstt=firstt):
                    o = out[0] if isinstance(out, tuple) else out
                    capture.append(float((o[0, memt] - o[0, firstt]).abs().max()))
                hooks.append(mod.register_forward_hook(cap))
    try:
        with torch.no_grad():
            o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    finally:
        for h in hooks:
            h.remove()
    return [h[0].detach() for h in o.hidden_states]


def k3_probe(model, tok, ids, enc_cpu, device) -> dict:
    """Causality with a negative control (design K3) on one prompt: perturb the token at the last member of the largest group."""
    import torch
    gs = groups_of(ids)
    if not gs:
        return {"skipped": "no groups"}
    big = max(gs, key=len)
    p = int(big[-1])
    if p == 0:
        return {"skipped": "last member at 0"}
    ids2 = list(ids)
    ids2[p] = 1 if ids2[p] != 1 else 2
    enc2 = {k: v.clone() for k, v in enc_cpu.items()}
    enc2["input_ids"][0, p] = ids2[p]
    out = {"position": p, "group_size": int(len(big))}
    for name, P_of in (("first_member", first_member_matrix), ("group_mean", m1w.group_matrix)):
        # the perturbation changes the token at p only, so the groups of the perturbed prompt differ (p leaves its group); the patch matrix is built from the ORIGINAL ids
        # for both runs so that the patch itself is the same operator and only the input differs
        P = P_of(ids)
        mem, first = member_index(ids)
        worst = 0.0
        for arm in ("A", "M"):
            h1 = run_patched(model, enc_cpu, device, P, arm, (0, 6), mem, first)
            h2 = run_patched(model, enc2, device, P, arm, (0, 6), mem, first)
            worst = max(worst, max(float((a[:p] - b[:p]).abs().max()) for a, b in zip(h1, h2)))
        out[name + "_max_abs_before_p"] = worst
    return out


def one_pass(model, tok, prompt: str, device, do_k3: bool) -> dict:
    import torch
    from core.config import PROMPTS
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    iu, ju, _ = m1u.same_pairs(ids)
    P1 = first_member_matrix(ids)
    mem, first = member_index(ids)
    base = run_patched(model, enc, device, None, None, None)
    ident = run_patched(model, enc, device, np.eye(len(ids), dtype=np.float32), "A", (0, L))
    rec = {"prompt": prompt, "n": len(ids), "ids": ids, "i": iu.tolist(), "j": ju.tolist(),
           "k2_identity_max_abs": max(float((a - b).abs().max()) for a, b in zip(base, ident))}
    braw, bcen, bmu = pair_cos(base, iu, ju)
    rec["base_raw_all"] = [braw[t].tolist() for t in range(1, L + 1)]
    rec["base"] = {"raw": {str(t): braw[t].tolist() for t in TS}, "cen": {str(t): bcen[t].tolist() for t in TS}}
    rec["runs"] = {}
    for arm in ("A", "M"):
        for lo, hi in WIN[arm]:
            cap = []
            hs = run_patched(model, enc, device, P1, arm, (lo, hi), mem, first, capture=cap)
            raw, cen, _ = pair_cos(hs, iu, ju, base_mu=bmu)
            run = {"raw": {str(t): raw[t].tolist() for t in TS}, "cen": {str(t): cen[t].tolist() for t in TS},
                   "k4_members_vs_first_max_abs": max(cap) if cap else 0.0}
            run["min_raw_cos_upto_hi"] = float(min(raw[t].min() for t in range(1, hi + 1))) if (arm == "A" and lo == 0 and len(iu)) else None
            rec["runs"][f"{arm}{lo}-{hi}"] = run
    rec["k3"] = k3_probe(model, tok, ids, {k: v for k, v in enc.items()}, device) if do_k3 else None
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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1y.md", "code": code_sha(), "seeds": list(SEEDS), "steps": list(STEPS), "windows": {k: v for k, v in WIN.items()},
                 "prompts": list(V1), "ts": list(TS), "dtype": "float32", "tf32": False, "hf_home": os.environ.get("HF_HOME", "")}, require=["steps"])
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    t0, first_print = time.time(), True
    for seed in a.seeds:
        (out / f"seed{seed}" / "records").mkdir(parents=True, exist_ok=True)
        for step in STEPS:
            todo = [p for p in V1 if not rec_path(out, seed, step, p).exists()]
            if not todo:
                continue
            model = from_pretrained_eager(GPTNeoXForCausalLM, repo_for(seed), revision=f"step{step}", torch_dtype=torch.float32).to(device).eval()
            for k, p in enumerate(todo):
                rec = one_pass(model, tok, p, device, do_k3=(k == 0))
                rec.update(seed=seed, step=step, code=code_sha())
                check_populated(rec)
                write_record(rec_path(out, seed, step, p), rec, require=["base"], indent=None)
                if first_print:
                    g = lambda r: float(np.median(r["cen"]["24"]))
                    print(f"first record populated: seed {seed} step {step} {p} pairs {len(rec['i'])} identity max|diff| {rec['k2_identity_max_abs']:.1e} k3 {json.dumps(rec['k3'])} "
                          f"centred median at 24: base {g(rec['base']):.3f} " + " ".join(f"{k_} {g(v):.3f}" for k_, v in rec["runs"].items()), flush=True)
                    first_print = False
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
    k1, k2, k4, k5 = 0.0, 0.0, 0.0, 1.0
    k3 = {"first_member_max_abs": 0.0, "group_mean_min_over_probes": float("inf"), "n_probes": 0, "n_skipped": 0}
    for (seed, s, p), r in M.items():
        ref = json.loads(m1u.rec_path(M1U, seed, s, p).read_text())
        if ref["i"] != r["i"] or ref["j"] != r["j"]:
            raise Refused(f"{seed} {s} {p}: pair set differs from C5 M1u's")
        k1 = max(k1, float(np.abs(np.asarray(ref["G_raw"])[1:L + 1] - np.asarray(r["base_raw_all"])).max()))
        k2 = max(k2, r["k2_identity_max_abs"])
        for key, run in r["runs"].items():
            k4 = max(k4, run["k4_members_vs_first_max_abs"])
            if run["min_raw_cos_upto_hi"] is not None:
                k5 = min(k5, run["min_raw_cos_upto_hi"])
        if r["k3"] is not None:
            if "skipped" in r["k3"]:
                k3["n_skipped"] += 1
            else:
                k3["n_probes"] += 1
                k3["first_member_max_abs"] = max(k3["first_member_max_abs"], r["k3"]["first_member_max_abs_before_p"])
                k3["group_mean_min_over_probes"] = min(k3["group_mean_min_over_probes"], r["k3"]["group_mean_max_abs_before_p"])
    if k3["n_probes"] == 0:
        raise Refused("K3 never ran (no probe prompt had a group)")
    if k1 > 1e-5 or k2 > 0 or k4 > 0 or k5 < 1 - 1e-5 or k3["first_member_max_abs"] > 0 or not (k3["group_mean_min_over_probes"] > 0):
        raise Refused(f"known answers fail: K1 {k1:.2e} (1e-5), K2 {k2:.2e} (0), K4 members vs first {k4:.2e} (0), K5 {k5:.7f}, K3 {k3} (first-member must move nothing earlier: 0; group-mean must move something: > 0 on every probe)")
    return {"K1_baseline_cos_vs_c5m1u_worst": k1, "K2_identity_patch_max_abs": k2, "K3": k3, "K4_members_equal_first_max_abs": k4, "K5_arm_A_from0_min_cos": k5}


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
        bm = float(np.median(base[24]))
        out[fr] = {"base_median": {str(t): float(np.median(base[t])) for t in TS}}
        for key in KEYS:
            g = {t: np.concatenate([np.asarray(M[(seed, step, p)]["runs"][key][fr][str(t)]) for p in V1]) for t in TS}
            med = {str(t): float(np.median(g[t])) for t in TS}
            R = (med["24"] - bm) / max(1.0 - bm, 1e-12)
            out[fr][key] = {"median": med, "R": R, "label": label(R)}
    return out


def read(a) -> int:
    out = Path(a.out)
    M = load(out)
    ka = known_answers(M)
    res = {"known_answers": ka, "code": code_sha(), "cells": {}, "sentences": {}, "headline": {}}
    for s in STEPS:
        cs = {str(sd): cell(M, sd, s) for sd in SEEDS}
        res["cells"][str(s)] = cs
        for key in KEYS:
            sent = {fr: sentence([cs[str(sd)][fr][key]["label"] for sd in SEEDS]) for fr in FRAMES}
            res["sentences"][f"step{s}_{key}"] = sent
            res["headline"][f"step{s}_{key}"] = sent["raw"] if sent["raw"] == sent["cen"] else "frames differ"
    res["populated_check"] = [res["cells"]["512"]["0"]["cen"]["A0-6"]["median"]["24"], res["cells"]["1000"]["0"]["cen"]["A0-6"]["median"]["24"], res["cells"]["4000"]["0"]["cen"]["A0-6"]["median"]["24"]]
    write_record(out / "results.json", res, require=["populated_check"])
    print(json.dumps(ka))
    for k, v in res["headline"].items():
        print("HEAD", k, v, "| raw:", res["sentences"][k]["raw"], "| cen:", res["sentences"][k]["cen"])
    for s, cs in res["cells"].items():
        for fr in FRAMES:
            for sd, c in cs.items():
                print("step", s, fr, "seed", sd, "base@24 %.3f" % c[fr]["base_median"]["24"], " ".join(f"{k}: R {c[fr][k]['R']:.2f}" for k in KEYS))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS), help="run only: which seeds to pass (read reads all of SEEDS)")
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
