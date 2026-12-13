"""C5 M1r: reconciling C5 M1l and M1d: the full cloud's moments with the same-id pairs masked, through C5 M1n's null and surrogate
(`design-C5m1r.md`, frozen before any output).

    HF_HOME=… python -m trackC_writeup.c5_m1r run  --out <dir> [--seeds 0 1 4]    # GPU pass
    python -m trackC_writeup.c5_m1r read --out <dir>      # known answers, the rule; refuses unless they hold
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
from trackA_force.a1a import DATA, REPO, V1
from trackA_force.a5_seeds import MAX_TOKENS, TOKENIZER, repo_for
from trackC_writeup import c2_aniso
from trackC_writeup import c5_m1n as m1n
from trackC_writeup.c5_m1_moments import K
from trackC_writeup.c5_m1x import moments

SEEDS = (0, 1, 4)
STEPS = (512, 1000)
FRAMES = ("cen", "raw")
BETA = 3.5
BETAS = (BETA,)
R_DRAWS = m1n.R_DRAWS
ALL_OF_IT, NEAR = 0.10, 0.10          # placed (design "The rule")
M1X = DATA / "trackC" / "c5m1x" / "2026-12-13"
M1N = DATA / "trackC" / "c5m1n" / "2026-12-13"
M1D = DATA / "trackC" / "c5m1d" / "2026-12-13"


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1r.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


# ---------------------------------------------------------------- the mask

def same_id_mask(ids: Sequence[int]) -> np.ndarray:
    """(n, n) float64: 0 at off-diagonal pairs with equal token ids, 1 elsewhere (the diagonal stays)."""
    ids = np.asarray(ids)
    same = (ids[:, None] == ids[None, :]) & ~np.eye(len(ids), dtype=bool)
    return (~same).astype(np.float64)


def n_masked(ids: Sequence[int]) -> int:
    from collections import Counter
    return int(sum(c * (c - 1) for c in Counter(ids).values()))


def moments_masked(G: np.ndarray, mask: np.ndarray) -> list:
    """m_k^S = (1/n²) Σ over unmasked pairs of G_ij^k, k = 1…K (float64, running product)."""
    G = np.asarray(G, np.float64)
    n2, P, out = G.shape[0] ** 2, G.copy(), []
    for _ in range(K):
        out.append(float((P * mask).sum() / n2))
        P = P * G
    return out


def _moments64_masked(G, mask_t) -> list:
    n2, P, ms = G.shape[0] ** 2, G.clone(), []
    for _ in range(K):
        ms.append(float((P * mask_t).sum() / n2))
        P = P * G
    return ms


def series_null_masked(clouds, mask: np.ndarray, seed: int, device: str, R: int = R_DRAWS, keep_draws: bool = False):
    """C5 M1n's `cloud_series_null` with the mask applied to each draw's Gram (common random numbers: one Z per draw for all states)."""
    import torch
    g = torch.Generator(device=device).manual_seed(seed)
    Us = m1n._tensors(clouds, device)
    n = Us[0].shape[0]
    mt = torch.as_tensor(mask, dtype=torch.float64, device=device)
    mu = [U.mean(0, keepdim=True) for U in Us]
    out, kept = np.zeros((R, len(Us), K)), []
    for r in range(R):
        Xs = m1n._draw(Us, mu, torch.randn(n, n, generator=g, device=device, dtype=torch.float32))
        for t, X in enumerate(Xs):
            out[r, t] = _moments64_masked((X @ X.T).double(), mt)
        if keep_draws:
            kept.append(Xs)
    return (out.mean(0), out.std(0), out, kept) if keep_draws else (out.mean(0), out.std(0))


def null_and_surrogate_masked(clouds, mask: np.ndarray, seed: int, device: str, betas=BETAS) -> dict:
    mn, sd, per_r, kept = series_null_masked(clouds, mask, seed, device, keep_draws=True)
    surr = {str(b): [] for b in betas}
    for r in range(len(kept)):
        n2, _ = series_null_masked([x for x in kept[r]], mask, seed + 7919 * (r + 1), device)
        for b in betas:
            surr[str(b)] += m1n.drop_stats(per_r[r], n2, b)
    return {"mn": mn, "sd": sd, "surr": surr}


# ---------------------------------------------------------------- the pass

def check_populated(rec: dict) -> None:
    for fr in FRAMES:
        for key in ("m_", "m_unmasked_", "mn_", "sd_"):
            a = np.asarray(rec[key + fr], float)
            if a.shape != (25, K) or not np.all(np.isfinite(a)):
                raise Refused(f"{rec.get('seed')} {rec.get('step')} {rec.get('prompt')}: {key}{fr} {a.shape}")
        if set(rec["surr_" + fr]) != {str(b) for b in BETAS}:
            raise Refused(f"surrogate betas in {rec.get('prompt')}")
    if rec["n_masked_pairs"] != n_masked(rec["ids"]):
        raise Refused(f"{rec.get('prompt')}: mask pair count")


def one_pass(model, tok, prompt: str, device, seed: int) -> dict:
    import torch
    from core.config import PROMPTS
    from core.models import layernorm_to_sphere
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    with torch.no_grad():
        o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    mask = same_id_mask(ids)
    U32s = [layernorm_to_sphere(h[0].to(torch.float32).cpu()).numpy() for h in o.hidden_states]
    clouds = {"raw": U32s, "cen": [c2_aniso.centred(U) for U in U32s]}
    rec = {"prompt": prompt, "n": len(ids), "ids": ids, "ids_sha": hashlib.sha256(str(ids).encode()).hexdigest()[:12],
           "n_masked_pairs": n_masked(ids)}
    for fr in FRAMES:
        Gs = [(U @ U.T).astype(np.float64) for U in clouds[fr]]
        rec["m_" + fr] = [moments_masked(G, mask) for G in Gs]
        rec["m_unmasked_" + fr] = [moments(G) for G in Gs]
        ns = null_and_surrogate_masked(clouds[fr], mask, seed=seed, device="cuda")
        rec["mn_" + fr], rec["sd_" + fr], rec["surr_" + fr] = ns["mn"].tolist(), ns["sd"].tolist(), ns["surr"]
    return rec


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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1r.md", "code": code_sha(), "K": K, "seeds": list(a.seeds),
                 "steps": list(STEPS), "prompts": list(V1), "frames": list(FRAMES), "beta": BETA, "R_draws": R_DRAWS,
                 "dtype": "float32", "tf32": False}, require=["steps"])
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
                write_record(rec_path(out, seed, step, p), rec, require=["m_cen"], indent=None)
                if first:
                    m, mu = np.array(rec["m_cen"]), np.array(rec["m_unmasked_cen"])
                    print(f"first record populated: seed {seed} step {step} {p} n {rec['n']} masked pairs {rec['n_masked_pairs']} "
                          f"cen m2 [-1] masked {m[-1, 1]:.5f} unmasked {mu[-1, 1]:.5f}; null m2 {rec['mn_cen'][-1][1]:.5f}", flush=True)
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
                M[(seed, s, p)] = r
    return M


def known_answers(M: dict) -> dict:
    """K1: the unmasked moments equal C5 M1x's; K4 is `check_populated`."""
    worst = 0.0
    for (seed, s, p), r in M.items():
        ref = json.loads((M1X / f"seed{seed}" / "records" / f"step{s}_{p}.json").read_text())
        if ref["ids_sha"] != r["ids_sha"]:
            raise Refused(f"{seed} {s} {p}: token ids differ from C5 M1x's")
        for fr in FRAMES:
            a, b = np.array(r["m_unmasked_" + fr]), np.array(ref["m_" + fr])
            worst = max(worst, float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))))
    if worst > 1e-9:
        raise Refused(f"K1 fails: unmasked moments differ from C5 M1x's by {worst:.2e} (tol 1e-9)")
    return {"K1_unmasked_vs_c5m1x_worst_rel": worst,
            "masked_pair_fraction_by_prompt": {p: M[(0, 512, p)]["n_masked_pairs"] / M[(0, 512, p)]["n"] ** 2 for p in V1}}


def masked_label(e_d: Optional[float], ref_dedup: Optional[float]) -> str:
    if e_d is None:
        return "not read"
    if e_d < ALL_OF_IT:
        return "same-id pairs are all of it"
    if ref_dedup is None or e_d >= ref_dedup - NEAR:
        return "a residual in other pairs"
    return "between"


def references(fr: str, step: int) -> dict:
    out = {"full": {}, "dedup": {}}
    f = M1N / "results.json"
    if f.exists():
        c = json.loads(f.read_text())["cells"][f"{fr}_beta{BETA}"][str(step)]
        out["full"] = {s: (None if v.get("thin") else v["E_D"]) for s, v in c.items()}
    f = M1D / "results.json"
    if f.exists():
        c = json.loads(f.read_text())["Q4"][fr]["cells"][str(step)]
        out["dedup"] = {s: (None if v.get("thin") else v["E_D"]) for s, v in c.items()}
    return out


def read(a) -> int:
    out = Path(a.out)
    pl = planted_checks()
    M = load(out)
    ka = known_answers(M)
    res = {"planted": pl, "known_answers": ka, "code": code_sha(), "cells": {}, "labels": {}, "references": {}}
    for fr in FRAMES:
        for step in STEPS:
            refs = references(fr, step)
            res["references"][f"{fr}_step{step}"] = refs
            cells = {}
            for seed in SEEDS:
                real = [d for p in V1 for d in m1n.drop_stats(np.array(M[(seed, step, p)]["m_" + fr]), np.array(M[(seed, step, p)]["mn_" + fr]), BETA)]
                surr = [d for p in V1 for d in M[(seed, step, p)]["surr_" + fr][str(BETA)]]
                cells[str(seed)] = m1n.excess(m1n.cell_of(real), m1n.cell_of(surr))
            labs = {s: masked_label(None if c["thin"] else c["E_D"], refs["dedup"].get(s)) for s, c in cells.items()}
            res["cells"][f"{fr}_step{step}"] = cells
            res["labels"][f"{fr}_step{step}"] = {"per_seed": labs, "sentence": m1n.sentence(list(labs.values()))}
    write_record(out / "results.json", res, require=["cells"])
    print(json.dumps(ka))
    print(json.dumps(pl["checks"]))
    for k, v in res["labels"].items():
        print("LABEL", k, json.dumps(v), "| full", json.dumps({s: (x and round(x, 3)) for s, x in res["references"][k]["full"].items()}),
              "dedup", json.dumps({s: (x and round(x, 3)) for s, x in res["references"][k]["dedup"].items()}))
        for s, c in res["cells"][k].items():
            print("   seed", s, "thin" if c["thin"] else {kk: round(x, 3) for kk, x in c.items() if kk in ("E_D", "D", "D_surrogate", "rho", "rho_surrogate", "s3p", "e3p")}, c.get("drops_real"))
    return 0


# ---------------------------------------------------------------- K2, K3: planted

def _pairs_series(n_u: int = 100, d: int = 64, T: int = 25, seed: int = 0):
    """2·n_u rows; rows 2j, 2j+1 share an id.  The shared direction drifts (a Gaussian-like wobble, so the masked series has drops of
    its own) and the pair parts steadily on top of it, so the unmasked cloud's drops are mostly the pairs'."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n_u, d))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    noise = rng.normal(size=(n_u, d))
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    wob = rng.normal(size=(n_u, d))
    wob /= np.linalg.norm(wob, axis=1, keepdims=True)
    ids = np.repeat(np.arange(n_u), 2).tolist()
    out = []
    for t in range(T):
        a = base + 0.5 * np.sin(1.1 * t + 0.3) * wob
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        s_ = 3.0 * t / (T - 1)
        b = a + s_ * noise
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        X = np.empty((2 * n_u, d))
        X[0::2], X[1::2] = a, b
        out.append(X)
    return out, ids


def _e_d(clouds, ids, masked: bool, device="cpu", seed=0, beta=BETA) -> dict:
    mask = same_id_mask(ids) if masked else np.ones((len(ids), len(ids)))
    mc = np.array([moments_masked(U @ U.T, mask) for U in clouds])
    ns = null_and_surrogate_masked(clouds, mask, seed=seed, device=device, betas=(beta,))
    real = m1n.drop_stats(mc, ns["mn"], beta)
    return m1n.excess(m1n.cell_of(real), m1n.cell_of(ns["surr"][str(beta)]))


def planted_checks(device: str = "cpu") -> dict:
    """K2: with an empty mask the pipeline is M1n's (gauss ≈ 0, clusters ≥ 0.2); K3: pairs parting reads ≥ 0.2 unmasked and < 0.10 masked."""
    out = {}
    for kind in ("gauss", "clusters"):
        real, surr = [], []
        for p in range(7):
            cl = m1n.planted_series(kind, seed=p)
            mask = np.ones((len(cl[0]), len(cl[0])))
            mc = np.array([moments_masked(U @ U.T, mask) for U in cl])
            ns = null_and_surrogate_masked(cl, mask, seed=p, device=device, betas=(BETA,))
            real += m1n.drop_stats(mc, ns["mn"], BETA)
            surr += ns["surr"][str(BETA)]
        out["empty_mask_" + kind] = m1n.excess(m1n.cell_of(real), m1n.cell_of(surr))
    pu, pm = [], []
    realu, realm, su, sm = [], [], [], []
    for p in range(7):
        cl, ids = _pairs_series(seed=p)
        for masked, real, surr in ((False, realu, su), (True, realm, sm)):
            mask = same_id_mask(ids) if masked else np.ones((len(ids), len(ids)))
            mc = np.array([moments_masked(U @ U.T, mask) for U in cl])
            ns = null_and_surrogate_masked(cl, mask, seed=p, device=device, betas=(BETA,))
            real += m1n.drop_stats(mc, ns["mn"], BETA)
            surr += ns["surr"][str(BETA)]
    out["pairs_unmasked"] = m1n.excess(m1n.cell_of(realu), m1n.cell_of(su))
    out["pairs_masked"] = m1n.excess(m1n.cell_of(realm), m1n.cell_of(sm))
    g, c, pu_, pm_ = out["empty_mask_gauss"], out["empty_mask_clusters"], out["pairs_unmasked"], out["pairs_masked"]
    ok = {"K2_empty_mask_gauss": (not g["thin"]) and abs(g["E_D"]) < m1n.D_SECOND,
          "K2_empty_mask_clusters": (not c["thin"]) and c["E_D"] >= m1n.D_BEYOND,
          "K3_pairs_unmasked_beyond": (not pu_["thin"]) and pu_["E_D"] >= m1n.D_BEYOND,
          "K3_pairs_masked_all_of_it": (not pm_["thin"]) and pm_["E_D"] < ALL_OF_IT}
    if not all(ok.values()):
        raise Refused(f"planted checks fail: {ok}; {json.dumps(out)[:1400]}")
    return {"checks": ok, "readings": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
