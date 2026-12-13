"""C5 M1l: where the k ≥ 3 part of a drop of E_β lives — tokens and pairs (`design-C5m1l.md`, frozen before any output).

T_{≥3} = (1/n²) Σ_ij h(G_ij), h(g) = ½ (e^{βg}/β − 1/β − g − βg²/2): the series' terms k ≥ 3 in closed form, so a transition's
ΔT_{≥3} splits exactly over pairs.  Per drop: the share of the top 5 tokens, the effective number of tokens, and the shares of
pairs involving position 0 / of equal token id / of cosine ≥ 0.5 / the rest; the same on the Gaussian-matched null (C5 M1n's).

    HF_HOME=… python -m trackC_writeup.c5_m1l run  --out <dir> [--seeds 0 1 4]    # GPU pass
    python -m trackC_writeup.c5_m1l read --out <dir>      # known answers, cells, the rule; refuses unless they hold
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
from trackC_writeup import c5_m1n as m1n
from trackC_writeup.c5_m1_moments import K, terms
from trackC_writeup.c5_m1x import moments

SEEDS = (0, 1, 4)
STEPS = (256, 512, 1000)
FRAMES = ("cen", "raw")
BETA = 3.5
R_NULL = 3
THIN = 10
BAR = 0.25                     # placed: a class's excess over the null (design "The rule")
FEW_TOP5, FEW_NEFF = 0.5, 0.10 # placed: "a few tokens": top-5 share of the cloud, and its effective number of tokens as a share of n
TIGHT = 0.5                    # placed: the cosine of a "tight" pair
PRIMARY_STEPS = (512, 1000)
LABELS = ("the first token", "repeated tokens", "a few tokens", "tight pairs", "no concentration beyond the null")
M1X = DATA / "trackC" / "c5m1x" / "2026-12-13"


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1l.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


# ---------------------------------------------------------------- pure

def h(g: np.ndarray, beta: float = BETA) -> np.ndarray:
    """The terms k ≥ 3 of E_β as a function of one cosine."""
    return 0.5 * (np.exp(beta * g) / beta - 1.0 / beta - g - beta * g ** 2 / 2.0)


def pair_stats(Gp: np.ndarray, Gc: np.ndarray, ids: Sequence[int], beta: float = BETA) -> dict:
    """The decomposition of ΔT_{≥3} between two Grams of one prompt (states t−1 and t), float64."""
    Gp, Gc = np.asarray(Gp, np.float64), np.asarray(Gc, np.float64)
    n = Gp.shape[0]
    c = (h(Gc, beta) - h(Gp, beta)) / n ** 2
    total = float(c.sum())
    r = c.sum(1)
    if abs(total) < 1e-300:
        return {"total": total, "thin": True}
    sgn = 1.0 if total > 0 else -1.0
    top5 = float(np.sort(r * sgn)[::-1][:5].sum() / abs(total))
    neff = float(np.abs(r).sum() ** 2 / max(float((r ** 2).sum()), 1e-300))
    ids = np.asarray(ids)
    first = np.zeros((n, n), bool)
    first[0, :] = first[:, 0] = True
    off = ~np.eye(n, dtype=bool)
    same = (ids[:, None] == ids[None, :]) & off & ~first
    tight = (np.maximum(np.abs(Gp), np.abs(Gc)) >= TIGHT) & off & ~first & ~same
    rest = ~(first | same | tight)
    sh = {k: float(c[m].sum() / total) for k, m in (("first", first), ("same", same), ("tight", tight), ("rest", rest))}
    return {"total": total, "thin": False, "top5": top5, "neff_over_n": neff / n, **sh}


KEYS = ("top5", "neff_over_n", "first", "same", "tight", "rest")


def label(exc: dict, cloud: dict, null: dict) -> str:
    """First match of the design's rule: class excesses over the null (cloud − null, paired by drop) for the first token, repeated
    ids and tight pairs; "a few tokens" on the cloud's own concentration against a null that is not concentrated (the null
    mixes tokens, so its per-token statistics are a spread baseline, not a paired one)."""
    if exc["first"] >= BAR:
        return "the first token"
    if exc["same"] >= BAR:
        return "repeated tokens"
    if cloud["top5"] >= FEW_TOP5 and cloud["neff_over_n"] < FEW_NEFF and null["neff_over_n"] >= FEW_NEFF:
        return "a few tokens"
    if exc["tight"] >= BAR:
        return "tight pairs"
    return "no concentration beyond the null"


def sentence(labels: Sequence[str]) -> str:
    for lab in dict.fromkeys(labels):
        if lab != "not read" and sum(x == lab for x in labels) >= 2:
            return lab
    return "mixed"


def medians(stats: list) -> dict:
    return {k: float(np.median([s[k] for s in stats])) for k in KEYS}


def paired_excess(pairs: list) -> dict:
    """pairs: [(cloud_stat, null_stat)] at the same drops; the median over drops of cloud − null, per statistic."""
    return {k: float(np.median([c[k] - n[k] for c, n in pairs])) for k in KEYS}


# ---------------------------------------------------------------- the pass

def series_stats(Gs: Sequence[np.ndarray], ids) -> list:
    return [pair_stats(Gs[t - 1], Gs[t], ids) for t in range(1, len(Gs))]


def one_pass(model, tok, prompt: str, device, seed: int) -> dict:
    import torch
    from core.config import PROMPTS
    from core.models import layernorm_to_sphere
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    with torch.no_grad():
        o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    clouds = {"raw": [], "cen": []}
    for hs in o.hidden_states:
        U32 = layernorm_to_sphere(hs[0].to(torch.float32).cpu()).numpy()
        clouds["raw"].append(U32)
        clouds["cen"].append(c2_aniso.centred(U32))
    rec = {"prompt": prompt, "n": len(ids), "ids": ids}
    for fr in FRAMES:
        Gs = [(U @ U.T).astype(np.float64) if fr == "raw" else U @ U.T for U in clouds[fr]]
        rec["m_" + fr] = [moments(G) for G in Gs]
        rec["cloud_" + fr] = series_stats(Gs, ids)
        # the null: R_NULL draws, one Z per draw for all states; the statistic is averaged over the draws
        g = torch.Generator(device="cuda").manual_seed(seed)
        Us = m1n._tensors(clouds[fr], "cuda")
        mu = [U.mean(0, keepdim=True) for U in Us]
        draws = []
        for _ in range(R_NULL):
            Xs = m1n._draw(Us, mu, torch.randn(len(ids), len(ids), generator=g, device="cuda", dtype=torch.float32))
            draws.append(series_stats([(X @ X.T).double().cpu().numpy() for X in Xs], ids))
        null = _average(draws)
        rec["null_" + fr] = null
    return rec


def check_populated(rec: dict) -> None:
    for fr in FRAMES:
        m = np.asarray(rec["m_" + fr], float)
        if m.shape != (25, K) or not np.all(np.isfinite(m)):
            raise Refused(f"{rec.get('seed')} {rec.get('step')} {rec.get('prompt')}: m_{fr} {m.shape}")
        for key in ("cloud_", "null_"):
            st = rec[key + fr]
            if len(st) != 24:
                raise Refused(f"{key}{fr}: {len(st)} transitions")
            for s in st:
                for k, v in s.items():
                    if k != "thin" and not np.isfinite(v):
                        raise Refused(f"{key}{fr}: non-finite {k}")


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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1l.md", "code": code_sha(), "K": K,
                 "seeds": list(a.seeds), "steps": list(STEPS), "prompts": list(V1), "frames": list(FRAMES), "beta": BETA,
                 "R_null": R_NULL, "dtype": "float32", "tf32": False}, require=["steps"])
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
                    c = [s for s in rec["cloud_cen"] if not s["thin"]][12]
                    print(f"first record populated: seed {seed} step {step} {p} n {rec['n']} cen transition 13: "
                          f"top5 {c['top5']:.3f} neff/n {c['neff_over_n']:.3f} first {c['first']:.3f} same {c['same']:.3f} "
                          f"tight {c['tight']:.3f}", flush=True)
                    first = False
            del model
            torch.cuda.empty_cache()
        print(f"seed {seed} done ({time.time() - t0:.0f} s)", flush=True)
    return 0


# ---------------------------------------------------------------- the reading

def load(out: Path) -> Dict[tuple, dict]:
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
    """K1: Σ_ij c_ij = ΔE − Δt₁ − Δt₂ from the moments; K2: classes sum to 1 (the stats' own); and the moments equal C5 M1x's."""
    worst, cls, m1x = 0.0, 0.0, 0.0
    for (seed, s, p), r in M.items():
        ref = json.loads((M1X / f"seed{seed}" / "records" / f"step{s}_{p}.json").read_text())
        for fr in FRAMES:
            m = np.array(r["m_" + fr])
            m1x = max(m1x, float(np.max(np.abs(m - np.array(ref["m_" + fr])) / np.maximum(np.abs(np.array(ref["m_" + fr])), 1e-300))))
            t = terms(m, BETA)
            dE = np.diff(t.sum(-1))
            d3 = dE - np.diff(t[:, 1]) - np.diff(t[:, 2])
            for i, st in enumerate(r["cloud_" + fr]):
                worst = max(worst, abs(st["total"] - d3[i]) / (abs(dE[i]) + 1e-12))
                if not st["thin"]:
                    cls = max(cls, abs(st["first"] + st["same"] + st["tight"] + st["rest"] - 1))
    if worst > 1e-6 or cls > 1e-9 or m1x > 1e-9:
        raise Refused(f"known answers fail: K1 worst {worst:.2e} (tol 1e-6), classes {cls:.2e}, moments vs C5 M1x {m1x:.2e}")
    return {"K1_total_vs_moments_worst_rel": worst, "K2_class_sum_worst": cls, "moments_vs_c5m1x_worst_rel": m1x}


def null_stats_of(clouds: Sequence[np.ndarray], ids, seed: int = 0, R: int = R_NULL, device: str = "cpu") -> list:
    """The null's per-transition statistics for a series of clouds (CRN, averaged over R draws), as the pass computes them."""
    import torch
    g = torch.Generator(device=device).manual_seed(seed)
    Us = m1n._tensors(clouds, device)
    mu = [U.mean(0, keepdim=True) for U in Us]
    n = Us[0].shape[0]
    draws = []
    for _ in range(R):
        Xs = m1n._draw(Us, mu, torch.randn(n, n, generator=g, device=device, dtype=torch.float32))
        draws.append(series_stats([(X @ X.T).double().cpu().numpy() for X in Xs], ids))
    return _average(draws)


def _average(draws: list) -> list:
    out = []
    for t in range(len(draws[0])):
        ok = [dr[t] for dr in draws if not dr[t]["thin"]]
        out.append({"thin": True, "total": float(np.mean([dr[t]["total"] for dr in draws]))} if not ok else
                   {"thin": False, "total": float(np.mean([x["total"] for x in ok])),
                    **{k: float(np.mean([x[k] for x in ok])) for k in KEYS}})
    return out


def planted_checks() -> dict:
    """K3, on the whole readout (cloud − null): a planted token jump, planted merging groups (equal ids; distinct ids), and a
    planted Gaussian series (anisotropic, so that many pairs are 'tight' in the null too)."""
    rng = np.random.default_rng(0)
    n, d = 120, 64

    def unit(X):
        return X / np.linalg.norm(X, axis=1, keepdims=True)
    base = unit(rng.normal(size=(n, d)))
    ids = rng.integers(0, 5000, n)

    def read_pair(c0, c1, ids_):
        cloud = series_stats([c0 @ c0.T, c1 @ c1.T], ids_)
        null = null_stats_of([c0, c1], ids_, seed=1)
        ex = paired_excess([(cloud[0], null[0])])
        cd, nd = {k: cloud[0][k] for k in KEYS}, {k: null[0][k] for k in KEYS}
        return {"label": label(ex, cd, nd), "cloud": cd, "null": nd, "excess": ex}
    cur = base.copy()
    cur[7] = unit((base[10:50].mean(0) * 5 + rng.normal(size=d) * 0.1)[None])[0]
    grp = slice(40, 70)
    c0 = base.copy()
    c0[grp] = unit(base[grp] * 0.9 + 0.5 * rng.normal(size=(30, d)) / np.sqrt(d) * 3)
    c1 = base.copy()
    common = unit(rng.normal(size=(1, d)))[0]
    c1[grp] = unit(0.95 * common + 0.3 * rng.normal(size=(30, d)) / np.sqrt(d))
    ids_eq = ids.copy()
    ids_eq[grp] = 77
    cl = m1n.planted_series("gauss", seed=3, n=n, d=d)
    cstats = series_stats([U @ U.T for U in cl], ids)
    nstats = null_stats_of(cl, ids, seed=2)
    e = terms(np.array([moments(U @ U.T) for U in cl]), BETA).sum(-1)
    pairs = [(cstats[i - 1], nstats[i - 1]) for i in range(1, 25)
             if (e[i - 1] - e[i]) / abs(e[i - 1]) > REL_TOL and not cstats[i - 1]["thin"] and not nstats[i - 1]["thin"]]
    exg = paired_excess(pairs)
    out = {"a_token_jump": read_pair(base, cur, ids), "b_equal_ids": read_pair(c0, c1, ids_eq),
           "b_distinct_ids": read_pair(c0, c1, ids),
           "c_gauss": {"label": label(exg, medians([c for c, _ in pairs]), medians([n_ for _, n_ in pairs])),
                       "n_drops": len(pairs), "excess": exg}}
    ok = {"a_few_tokens": out["a_token_jump"]["label"] == "a few tokens",
          "b_equal_ids_repeated": out["b_equal_ids"]["label"] == "repeated tokens",
          "b_distinct_ids_tight": out["b_distinct_ids"]["label"] == "tight pairs",
          "c_gauss_nothing": out["c_gauss"]["label"] == "no concentration beyond the null"}
    if not all(ok.values()):
        raise Refused(f"planted checks (K3) fail: {ok}; {json.dumps(out)[:1500]}")
    return {"checks": ok, "readings": out}


def read(a) -> int:
    out = Path(a.out)
    pl = planted_checks()
    M = load(out)
    ka = known_answers(M)
    res = {"planted": pl, "known_answers": ka, "code": code_sha(), "cells": {}, "labels": {}}
    for fr in FRAMES:
        for step in STEPS:
            for seed in SEEDS:
                prs, cs, ns = [], [], []
                for p in V1:
                    r = M[(seed, step, p)]
                    t = terms(np.array(r["m_" + fr]), BETA)
                    e = t.sum(-1)
                    for i in range(1, 25):
                        if (e[i - 1] - e[i]) / abs(e[i - 1]) > REL_TOL:
                            c, nl = r["cloud_" + fr][i - 1], r["null_" + fr][i - 1]
                            if not c["thin"] and not nl["thin"]:
                                prs.append((c, nl)); cs.append(c); ns.append(nl)
                cell = {"drops_paired": len(prs), "thin": len(prs) < THIN}
                if not cell["thin"]:
                    cell["cloud"], cell["null"], cell["excess"] = medians(cs), medians(ns), paired_excess(prs)
                    cell["label"] = label(cell["excess"], cell["cloud"], cell["null"])
                res["cells"].setdefault(fr, {}).setdefault(str(step), {})[str(seed)] = cell
    for fr in FRAMES:
        for step in PRIMARY_STEPS:
            cells = res["cells"][fr][str(step)]
            labs = [c.get("label", "not read") for c in cells.values()]
            res["labels"][f"{fr}_step{step}"] = {"per_seed": dict(zip(cells, labs)), "sentence": sentence(labs)}
    write_record(out / "results.json", res, require=["cells"])
    print(json.dumps(ka))
    print(json.dumps(pl["checks"]))
    for k, v in res["labels"].items():
        print("LABEL", k, json.dumps(v))
    for fr, bystep in res["cells"].items():
        for st, cells in bystep.items():
            for sd, c in cells.items():
                if c["thin"]:
                    print(fr, st, sd, "thin", c["drops_paired"])
                else:
                    print(fr, st, sd, c["drops_paired"], "cloud", {k: round(x, 3) for k, x in c["cloud"].items()},
                          "null", {k: round(x, 3) for k, x in c["null"].items()}, "EXCESS", {k: round(x, 3) for k, x in c["excess"].items()}, c["label"])
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
