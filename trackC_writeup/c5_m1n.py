"""C5 M1n: what E_β's k ≥ 3 terms are — a Gaussian-matched null (`design-C5m1n.md`, frozen before any output).

For each state's cloud U (n unit rows) the null is X = renormalise(Z (U − μ) / √n + μ), Z standard normal (n × n), one Z per draw
shared by every state (common random numbers): Gaussian with U's mean and covariance.  Its moments (mean over R draws) feed the
same E_β / drop functions as the cloud's.  **The calibration is a surrogate**: each draw X_r is itself run through the same
operator (R2 draws), which gives the reading the pipeline returns when the truth is Gaussian with this cloud's spectrum and
n / d; the unit reads the excess D − D_surrogate.

    HF_HOME=… python -m trackC_writeup.c5_m1n run  --out <dir> [--seeds 0 1 4]    # GPU pass
    python -m trackC_writeup.c5_m1n read --out <dir>     # calibration, C3–C5, the cells and the rule; refuses unless they hold
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from core.records import write_record
from trackA_force.a1a import DATA, REPO, V1
from trackA_force.a5_seeds import MAX_TOKENS, REL_TOL, TOKENIZER, repo_for
from trackC_writeup import c2_aniso
from trackC_writeup.c5_m1_moments import K, energy, terms
from trackC_writeup.c5_m1x import moments

SEEDS = (0, 1, 4)
STEPS = (128, 256, 512, 1000)
FRAMES = ("raw", "cen")
BETAS = (1.0, 3.5, 5.0)
R_DRAWS = 6                    # draws of the null, and of the surrogate's null
THIN = 10                      # placed: a cell with fewer drops is not read
D_BEYOND, D_SECOND = 0.20, 0.10      # placed (design "The rule"), on the excess D − D_surrogate
LOWER_TOL = 0.25               # placed: C3
CEN_M1_ABS = 0.01              # placed 2026-12-13 after C3's first read refused (design "Amendment"): the centred cloud's m1 ≈ 1e-5
PRIMARY = ((("raw", 3.5, 512)), (("cen", 3.5, 512)))
M1X = DATA / "trackC" / "c5m1x" / "2026-12-13"


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1n.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


# ---------------------------------------------------------------- the null

def _moments64(G) -> list:
    P, ms = G.clone(), []
    for _k in range(K):
        ms.append(float(P.mean()))
        P = P * G
    return ms


def _tensors(clouds, device):
    import torch
    return [U.to(device=device, dtype=torch.float32) if torch.is_tensor(U)
            else torch.as_tensor(np.asarray(U), dtype=torch.float32, device=device) for U in clouds]


def _draw(Us, mu, Z):
    """One Gaussian-matched draw of every cloud of a series, with the same Z (n × n): a list of unit-row tensors."""
    out = []
    for U, m in zip(Us, mu):
        X = Z @ (U - m) / U.shape[0] ** 0.5 + m
        out.append(X / X.norm(dim=1, keepdim=True).clamp_min(1e-12))
    return out


def cloud_series_null(clouds, seed: int, device: str, R: int = R_DRAWS, keep_draws: bool = False):
    """(mean, std) over R draws of m_k (k = 1…K) of the Gaussian-matched null of each cloud in a series (n unit rows each);
    with ``keep_draws`` also the draws' own moments (R, T, K) and clouds.  **Common random numbers**: draw r uses one Z for
    every state, so the null's change between states is the cloud's change in mean and covariance, not fresh sampling noise."""
    import torch
    g = torch.Generator(device=device).manual_seed(seed)
    Us = _tensors(clouds, device)
    n = Us[0].shape[0]
    if any(U.shape[0] != n for U in Us):
        raise Refused("clouds of different n in one series")
    mu = [U.mean(0, keepdim=True) for U in Us]
    out, kept = np.zeros((R, len(Us), K)), []
    for r in range(R):
        Xs = _draw(Us, mu, torch.randn(n, n, generator=g, device=device, dtype=torch.float32))
        for t, X in enumerate(Xs):
            out[r, t] = _moments64((X @ X.T).double())
        if keep_draws:
            kept.append(Xs)
    return (out.mean(0), out.std(0), out, kept) if keep_draws else (out.mean(0), out.std(0))


def null_and_surrogate(clouds, seed: int, device: str, betas=BETAS) -> dict:
    """The null (mean over R draws) of a series, and the surrogate: each draw X_r is a series that is Gaussian by construction;
    run through the operator again (R2 = R draws) its drops give the reading D_surrogate when the truth is second order.
    Returns the null's mean and std moments and, per β, the surrogate's drop records pooled over r."""
    mn, sd, per_r, kept = cloud_series_null(clouds, seed, device, keep_draws=True)
    surr = {str(b): [] for b in betas}
    for r in range(len(kept)):
        n2, _ = cloud_series_null([x for x in kept[r]], seed + 7919 * (r + 1), device)
        for b in betas:
            surr[str(b)] += drop_stats(per_r[r], n2, b)
    return {"mn": mn, "sd": sd, "surr": surr}


# ---------------------------------------------------------------- the read (pure)

def drop_stats(m_cloud: np.ndarray, m_null: np.ndarray, beta: float) -> list:
    """Per drop of the cloud's E_β series (25 states): shares s_k of the cloud's drop, the null's terms over the cloud's drop
    e_k, ρ = ΔE^null / ΔE and D = s_{≥3} − e_{≥3}."""
    tc, tn = terms(m_cloud, beta), terms(m_null, beta)
    ec, en = tc.sum(-1), tn.sum(-1)
    out = []
    for i in range(1, ec.shape[0]):
        if (ec[i - 1] - ec[i]) / abs(ec[i - 1]) <= REL_TOL:
            continue
        dE = ec[i] - ec[i - 1]
        c1, c2 = tc[i, 1] - tc[i - 1, 1], tc[i, 2] - tc[i - 1, 2]
        n1, n2 = tn[i, 1] - tn[i - 1, 1], tn[i, 2] - tn[i - 1, 2]
        dEn = en[i] - en[i - 1]
        s3, e3 = (dE - c1 - c2) / dE, (dEn - n1 - n2) / dE
        out.append({"t": i, "s1": c1 / dE, "s2": c2 / dE, "s3p": s3, "e1": n1 / dE, "e2": n2 / dE, "e3p": e3,
                    "rho": dEn / dE, "D": s3 - e3})
    return out


def cell_of(drops: list) -> dict:
    n = len(drops)
    if n < THIN:
        return {"drops": n, "thin": True}
    return {"drops": n, "thin": False,
            **{k: float(np.median([d[k] for d in drops])) for k in ("s1", "s2", "s3p", "e1", "e2", "e3p", "rho", "D")}}


def excess(real: dict, surr: dict) -> dict:
    """The cell's excess over the surrogate: E_D = D − D_surrogate (medians over each one's drops), and ρ beside it."""
    if real.get("thin") or surr.get("thin"):
        return {"thin": True, "drops_real": real["drops"], "drops_surrogate": surr["drops"]}
    return {"thin": False, "drops_real": real["drops"], "drops_surrogate": surr["drops"], "D": real["D"],
            "D_surrogate": surr["D"], "E_D": real["D"] - surr["D"], "rho": real["rho"], "rho_surrogate": surr["rho"],
            "s3p": real["s3p"], "e3p": real["e3p"]}


def label(c: dict) -> str:
    if c.get("thin"):
        return "not read"
    e = c["E_D"]
    if e >= D_BEYOND:
        return "beyond second order"
    if abs(e) < D_SECOND:
        return "second order"
    if e <= -D_SECOND:
        return "below the null"
    return "graded"


def sentence(labels: Sequence[str]) -> str:
    """The label shared by at least 2 of the 3 seeds, else "mixed"."""
    for lab in dict.fromkeys(labels):
        if lab != "not read" and sum(x == lab for x in labels) >= 2:
            return lab
    return "mixed"


# ---------------------------------------------------------------- calibration on planted clouds

def planted_series(kind: str, seed: int, n: int = 200, d: int = 64, T: int = 25) -> List[np.ndarray]:
    """25 unit-row clouds over the SAME tokens (fixed latents), as layers of one prompt are.  'gauss': x_i(t) = μ_t + √Λ_t z_i
    with a drifting spectrum and mean (the Gaussian null holds); 'clusters': 4 tight clusters (fixed assignment, orthogonal
    centres) whose weight moves along the series, plus fixed isotropic noise."""
    rng = np.random.default_rng(seed)
    centres = np.linalg.qr(rng.normal(size=(d, 4)))[0].T
    z = rng.normal(size=(n, d))
    a = rng.integers(0, 4, n)
    lam0 = np.arange(1, d + 1, dtype=float)
    out = []
    for t in range(T):
        if kind == "gauss":
            alpha = 1.0 + 0.8 * np.sin(1.3 * t)
            lam = lam0 ** (-alpha)
            lam /= lam.sum()
            mu = np.zeros(d)
            mu[0] = 0.15 * (1 + np.sin(0.9 * t))
            X = mu + z * np.sqrt(lam)
        else:
            w = 2.0 + 1.5 * np.sin(1.3 * t)
            X = w * centres[a] + z / np.sqrt(d)
        out.append(X / np.linalg.norm(X, axis=1, keepdims=True))
    return out


def calibrate(beta: float = 3.5, n_prompts: int = 7, device: str = "cpu") -> dict:
    """The planted null and planted effect through the full pipeline (design C1, C2): pooled drops of 7 'prompts', the excess
    over the surrogate."""
    res = {}
    for kind in ("gauss", "clusters"):
        real, surr = [], []
        for p in range(n_prompts):
            cl = planted_series(kind, seed=p)
            mc = np.array([moments(U @ U.T) for U in cl])
            ns = null_and_surrogate(cl, seed=p, device=device, betas=(beta,))
            real += drop_stats(mc, ns["mn"], beta)
            surr += ns["surr"][str(beta)]
        res[kind] = excess(cell_of(real), cell_of(surr))
    return res


# ---------------------------------------------------------------- the pass

def one_pass(model, tok, prompt: str, device, seed: int) -> dict:
    import torch
    from core.config import PROMPTS
    from core.models import layernorm_to_sphere
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    with torch.no_grad():
        o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    rec = {"prompt": prompt, "n": len(ids), "ids_sha": hashlib.sha256(str(ids).encode()).hexdigest()[:12]}
    clouds = {"raw": [], "cen": []}
    for h in o.hidden_states:
        U32 = layernorm_to_sphere(h[0].to(torch.float32).cpu()).numpy()
        clouds["raw"].append(U32)
        clouds["cen"].append(c2_aniso.centred(U32))
    for fr in FRAMES:
        rec["m_" + fr] = [moments((U @ U.T).astype(np.float64) if fr == "raw" else U @ U.T) for U in clouds[fr]]
        ns = null_and_surrogate(clouds[fr], seed=seed, device="cuda")
        rec["mn_" + fr], rec["sd_" + fr], rec["surr_" + fr] = ns["mn"].tolist(), ns["sd"].tolist(), ns["surr"]
    return rec


def check_populated(rec: dict) -> None:
    for fr in FRAMES:
        for key in ("m_", "mn_", "sd_"):
            a = np.asarray(rec[key + fr], float)
            if a.shape != (25, K) or not np.all(np.isfinite(a)):
                raise Refused(f"{rec.get('seed')} {rec.get('step')} {rec.get('prompt')}: {key}{fr} {a.shape}")
        if np.any(np.asarray(rec["sd_" + fr]) < 0):
            raise Refused(f"negative std in {rec.get('seed')} {rec.get('step')} {rec.get('prompt')}")
        if set(rec["surr_" + fr]) != {str(b) for b in BETAS}:
            raise Refused(f"surrogate betas {sorted(rec['surr_' + fr])} in {rec.get('seed')} {rec.get('step')} {rec.get('prompt')}")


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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1n.md", "code": code_sha(), "K": K,
                 "seeds": list(a.seeds), "steps": list(STEPS), "prompts": list(V1), "frames": list(FRAMES),
                 "R_draws": R_DRAWS, "dtype": "float32", "tf32": False}, require=["steps"])
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    t0, first = time.time(), True
    for seed in a.seeds:
        (out / f"seed{seed}" / "records").mkdir(parents=True, exist_ok=True)
        for step in STEPS:
            todo = [p for p in V1 if not rec_path(out, seed, step, p).exists()]
            if not todo:
                continue
            model = from_pretrained_eager(GPTNeoXForCausalLM, repo_for(seed), revision=f"step{step}",
                                          torch_dtype=torch.float32).to(device).eval()
            for p in todo:
                rec = one_pass(model, tok, p, device, seed=seed * 100003 + step)
                rec.update(seed=seed, step=step, code=code_sha())
                check_populated(rec)
                write_record(rec_path(out, seed, step, p), rec, require=["m_raw", "mn_raw"], indent=None)
                if first:
                    print(f"first record populated: seed {seed} step {step} {p} n {rec['n']} m1 raw[24] "
                          f"{rec['m_raw'][24][0]:.4f} null {rec['mn_raw'][24][0]:.4f}; m2 {rec['m_raw'][24][1]:.4f} "
                          f"null {rec['mn_raw'][24][1]:.4f}", flush=True)
                    first = False
            del model
            torch.cuda.empty_cache()
        print(f"seed {seed} done ({time.time() - t0:.0f} s)", flush=True)
    return 0


# ---------------------------------------------------------------- the reading

def load(out: Path, seeds: Sequence[int] = SEEDS) -> Dict[tuple, dict]:
    M = {}
    for seed in seeds:
        for s in STEPS:
            for p in V1:
                f = rec_path(out, seed, s, p)
                if not f.exists():
                    raise Refused(f"{f}: missing")
                r = json.loads(f.read_text())
                check_populated(r)
                M[(seed, s, p)] = {k: (r[k] if k.startswith("surr") else np.array(r[k])) for k in r if k[:2] in ("m_", "mn", "sd", "su")}
    return M


def known_answers(M: dict) -> dict:
    """C3, C4.  Amended after C3 refused on the first read (design "Amendment"): the centred cloud's m₁ is ≈ 1e-5 by centring, so
    a ratio to it is meaningless; its null is held to an absolute error (``CEN_M1_ABS``) instead."""
    worst, low = 0.0, {}
    for (seed, s, p), d in M.items():
        ref = json.loads((M1X / f"seed{seed}" / "records" / f"step{s}_{p}.json").read_text())
        for fr in FRAMES:
            r = np.array(ref["m_" + fr])
            worst = max(worst, float(np.max(np.abs(d["m_" + fr] - r) / np.maximum(np.abs(r), 1e-300))))
            for k, name in ((0, "m1"), (1, "m2")):
                if fr == "cen" and name == "m1":
                    err = np.abs(d["mn_cen"][:, 0] - d["m_cen"][:, 0])
                else:
                    err = np.abs(d["mn_" + fr][:, k] / d["m_" + fr][:, k] - 1)
                low.setdefault((fr, name), []).append(err.tolist())
    meds = {f"{fr}_{n}" + ("_abs" if (fr, n) == ("cen", "m1") else "_rel"): float(np.median(np.concatenate([np.array(x) for x in v])))
            for (fr, n), v in low.items()}
    bad = {k: v for k, v in meds.items() if v > (CEN_M1_ABS if k == "cen_m1_abs" else LOWER_TOL)}
    if worst > 1e-9 or bad:
        raise Refused(f"known answers fail: cloud moments vs C5 M1x worst relative {worst:.2e} (tol 1e-9); "
                      f"null's lower moments, median error {meds} (tol {LOWER_TOL} relative, cen m1 {CEN_M1_ABS} absolute)")
    return {"cloud_vs_c5m1x_worst_rel": worst, "null_lower_moment_median_error": meds}


def calibration_check(cal: dict) -> dict:
    g, c = cal["gauss"], cal["clusters"]
    ok = {"C1_planted_null": (not g["thin"]) and abs(g["E_D"]) < D_SECOND,
          "C2_planted_effect": (not c["thin"]) and c["E_D"] >= D_BEYOND}
    if not all(ok.values()):
        raise Refused(f"calibration fails: {ok}; planted null {g}; planted effect {c}")
    return {"checks": ok, "planted_null": g, "planted_effect": c}


def read(a) -> int:
    out = Path(a.out)
    cal = calibration_check(calibrate(device="cuda" if _has_cuda() else "cpu"))
    M = load(out)
    ka = known_answers(M)
    res = {"calibration": cal, "known_answers": ka, "code": code_sha(), "cells": {}, "labels": {}}
    for fr in FRAMES:
        for b in BETAS:
            for step in STEPS:
                for seed in SEEDS:
                    real = [d for p in V1 for d in drop_stats(M[(seed, step, p)]["m_" + fr], M[(seed, step, p)]["mn_" + fr], b)]
                    surr = [d for p in V1 for d in M[(seed, step, p)]["surr_" + fr][str(b)]]
                    res["cells"].setdefault(f"{fr}_beta{b}", {}).setdefault(str(step), {})[str(seed)] = excess(cell_of(real), cell_of(surr))
    for fr, b, step in PRIMARY:
        cells = res["cells"][f"{fr}_beta{b}"][str(step)]
        labs = {s: label(c) for s, c in cells.items()}
        res["labels"][f"{fr}_beta{b}_step{step}"] = {"per_seed": labs, "sentence": sentence(list(labs.values()))}
    write_record(out / "results.json", res, require=["cells"])
    print(json.dumps(ka))
    print(json.dumps(cal))
    for k, v in res["labels"].items():
        print("LABEL", k, json.dumps(v))
    for key, bystep in res["cells"].items():
        for st, c in bystep.items():
            print(key, st, {s: ({k: round(x, 3) for k, x in v.items() if k in ("s3p", "e3p", "D", "D_surrogate", "E_D", "rho", "rho_surrogate")} if not v["thin"] else "thin") for s, v in c.items()})
    return 0


def _has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
