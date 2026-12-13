"""C5 M1e: which feature of dedup leaves 0.15: re-centring, fewer rows, or position (`design-C5m1e.md`, frozen before any output).

Arms on the centred cloud (β 3.5, steps 512 / 1000, seeds 0 / 1 / 4), each through C5 M1n's null and surrogate:
  full      all rows, centred over themselves                    (the known answer: C5 M1n's cell)
  dedup_fc  the dedup rows of the full-centred cloud             (no re-centring)
  sub       a random subset of the dedup size, centred over itself (M1d's draw 0; the size control)
  head      the first n_u positions, centred over themselves       (the position control)

    HF_HOME=… python -m trackC_writeup.c5_m1e run  --out <dir> [--seeds 0 1 4]    # GPU pass
    python -m trackC_writeup.c5_m1e read --out <dir>      # known answers, the rule; refuses unless they hold
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, Sequence

import numpy as np

from core.records import write_record
from trackA_force.a1a import DATA, REPO, V1
from trackA_force.a5_seeds import MAX_TOKENS, TOKENIZER, repo_for
from trackC_writeup import c2_aniso
from trackC_writeup import c5_m1d as m1d
from trackC_writeup import c5_m1n as m1n
from trackC_writeup.c5_m1_moments import K
from trackC_writeup.c5_m1x import moments

SEEDS = (0, 1, 4)
STEPS = (512, 1000)
BETA = 3.5
BETAS = (BETA,)
ARMS = ("full", "dedup_fc", "sub", "head")
HOLDS, REMOVES, DEDUP_FC_BAR = 0.50, 0.20, 0.10      # placed (design "The rule")
M1X = DATA / "trackC" / "c5m1x" / "2026-12-13"
M1N = DATA / "trackC" / "c5m1n" / "2026-12-13"
M1D = DATA / "trackC" / "c5m1d" / "2026-12-13"


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1e.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


# ---------------------------------------------------------------- the arms (pure)

def arm_clouds(U32s: Sequence[np.ndarray], prompt: str, ids: Sequence[int]) -> Dict[str, list]:
    """The four series of unit-row clouds (one per state)."""
    n = len(ids)
    keep = m1d.keep_dedup(ids)
    n_u = len(keep)
    sub = m1d.keep_sub(prompt, 0, n, n_u)
    cfull = [c2_aniso.centred(U) for U in U32s]
    return {"full": cfull,
            "dedup_fc": [C[keep] for C in cfull],
            "sub": [c2_aniso.centred(U[sub]) for U in U32s],
            "head": [c2_aniso.centred(U[:n_u]) for U in U32s]}


# ---------------------------------------------------------------- the pass

def check_populated(rec: dict) -> None:
    for arm in ARMS:
        a = rec["arms"][arm]
        for key in ("m", "mn", "sd"):
            v = np.asarray(a[key], float)
            if v.shape != (25, K) or not np.all(np.isfinite(v)):
                raise Refused(f"{rec.get('seed')} {rec.get('step')} {rec.get('prompt')}: {arm} {key} {v.shape}")
        if set(a["surr"]) != {str(b) for b in BETAS}:
            raise Refused(f"{arm}: surrogate betas")


def one_pass(model, tok, prompt: str, device, seed: int) -> dict:
    import torch
    from core.config import PROMPTS
    from core.models import layernorm_to_sphere
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    with torch.no_grad():
        o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    U32s = [layernorm_to_sphere(h[0].to(torch.float32).cpu()).numpy() for h in o.hidden_states]
    clouds = arm_clouds(U32s, prompt, ids)
    rec = {"prompt": prompt, "n": len(ids), "n_unique": int(len(m1d.keep_dedup(ids))), "ids_sha": hashlib.sha256(str(ids).encode()).hexdigest()[:12],
           "dedup_rows": m1d.keep_dedup(ids).tolist(), "arms": {}}
    for arm in ARMS:
        cl = clouds[arm]
        ns = m1n.null_and_surrogate(cl, seed=seed, device="cuda", betas=BETAS)
        rec["arms"][arm] = {"m": [moments(U @ U.T) for U in cl], "mn": ns["mn"].tolist(), "sd": ns["sd"].tolist(), "surr": ns["surr"]}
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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1e.md", "code": code_sha(), "K": K, "seeds": list(a.seeds),
                 "steps": list(STEPS), "prompts": list(V1), "arms": list(ARMS), "beta": BETA, "R_draws": m1n.R_DRAWS,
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
                write_record(rec_path(out, seed, step, p), rec, require=["arms"], indent=None)
                if first:
                    print(f"first record populated: seed {seed} step {step} {p} n {rec['n']} n_unique {rec['n_unique']} "
                          + " ".join(f"{a_} m2[-1] {rec['arms'][a_]['m'][-1][1]:.5f}" for a_ in ARMS), flush=True)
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


def cell(M: dict, seed: int, step: int, arm: str) -> dict:
    real = [d for p in V1 for d in m1n.drop_stats(np.array(M[(seed, step, p)]["arms"][arm]["m"]), np.array(M[(seed, step, p)]["arms"][arm]["mn"]), BETA)]
    surr = [d for p in V1 for d in M[(seed, step, p)]["arms"][arm]["surr"][str(BETA)]]
    return m1n.excess(m1n.cell_of(real), m1n.cell_of(surr))


def known_answers(M: dict) -> dict:
    """K1: the full arm's E_D equals C5 M1n's cells; K2: moments equal C5 M1x's, and the dedup rows equal C5 M1d's."""
    worst, worst_m, rows_ok = 0.0, 0.0, True
    ref_n = json.loads((M1N / "results.json").read_text())["cells"][f"cen_beta{BETA}"]
    for seed in SEEDS:
        for step in STEPS:
            c = cell(M, seed, step, "full")
            r = ref_n[str(step)][str(seed)]
            if c["thin"] != r.get("thin"):
                raise Refused(f"K1: thin differs at {seed} {step}")
            if not c["thin"]:
                worst = max(worst, abs(c["E_D"] - r["E_D"]))
    for (seed, s, p), r in M.items():
        ref = json.loads((M1X / f"seed{seed}" / "records" / f"step{s}_{p}.json").read_text())
        a, b = np.array(r["arms"]["full"]["m"]), np.array(ref["m_cen"])
        worst_m = max(worst_m, float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))))
        d1 = json.loads((M1D / f"seed{seed}" / "records" / f"step{s}_{p}.json").read_text())
        rows_ok &= d1["rows"]["dedup"] == r["dedup_rows"]
    if worst > 1e-9 or worst_m > 1e-9 or not rows_ok:
        raise Refused(f"known answers fail: full-arm E_D vs C5 M1n {worst:.2e} (tol 1e-9), moments vs C5 M1x {worst_m:.2e}, dedup rows equal {rows_ok}")
    return {"K1_full_E_D_vs_c5m1n_worst_abs": worst, "K2_moments_vs_c5m1x_worst_rel": worst_m, "K2_dedup_rows_equal_c5m1d": rows_ok}


def arm_reading(arm: str, eds: Dict[str, float], dedup_eds: Dict[str, float]) -> str:
    """The design's rule on the three seeds' step-1000 E_D (None = thin)."""
    v = {s: e for s, e in eds.items() if e is not None}
    if len(v) < 2:
        return "not read"
    if arm in ("sub", "head"):
        if sum(e >= HOLDS for e in v.values()) >= 2:
            return "holds (size / position alone leaves the excess)"
        if sum(e < REMOVES for e in v.values()) >= 2:
            return "removes it (size / position alone removes it)"
        return "partly"
    if arm == "dedup_fc":
        low = [s for s, e in v.items() if e < DEDUP_FC_BAR and dedup_eds.get(s) is not None and dedup_eds[s] >= DEDUP_FC_BAR]
        if len(low) >= 2:
            return "re-centring makes the 0.15"
        if sum(e >= DEDUP_FC_BAR for e in v.values()) >= 2:
            return "not the centring"
        return "mixed"
    return "reference"


def sufficient(readings: Dict[str, str]) -> str:
    out = [a for a, r in readings.items() if r in ("re-centring makes the 0.15", "removes it (size / position alone removes it)")]
    return ", ".join(out) if out else "none alone"


def read(a) -> int:
    out = Path(a.out)
    pl = planted_checks()
    M = load(out)
    ka = known_answers(M)
    d = json.loads((M1D / "results.json").read_text())["Q4"]["cen"]["cells"]
    res = {"planted": pl, "known_answers": ka, "code": code_sha(), "cells": {}, "readings": {}}
    for step in STEPS:
        for arm in ARMS:
            res["cells"].setdefault(str(step), {})[arm] = {str(sd): cell(M, sd, step, arm) for sd in SEEDS}
    ded = {str(sd): (None if d[str(1000)][str(sd)].get("thin") else d["1000"][str(sd)]["E_D"]) for sd in SEEDS}
    res["dedup_E_D_c5m1d_step1000"] = ded
    for arm in ARMS:
        eds = {s: (None if c["thin"] else c["E_D"]) for s, c in res["cells"]["1000"][arm].items()}
        res["readings"][arm] = arm_reading(arm, eds, ded)
    res["sentence"] = sufficient(res["readings"])
    write_record(out / "results.json", res, require=["cells"])
    print(json.dumps(ka))
    print(json.dumps(pl["checks"]))
    print("SENTENCE", res["sentence"], json.dumps(res["readings"]))
    for step in STEPS:
        for arm in ARMS:
            print(step, arm, {s: ("thin %d" % c["drops_real"] if c["thin"] else {k: round(x, 3) for k, x in c.items() if k in ("E_D", "D", "D_surrogate", "rho", "rho_surrogate")} | {"drops": c["drops_real"]}) for s, c in res["cells"][str(step)][arm].items()})
    print("dedup (C5 M1d) E_D at 1000:", ded)
    return 0


# ---------------------------------------------------------------- K3: planted

def planted_checks() -> dict:
    """K3: the arm builders give unit rows, n_u rows each, and dedup_fc differs from a self-centred dedup (a large full-cloud mean)."""
    cl, ids = m1d._series_with_pairs(seed=0, n_u=60, d=32, T=5)
    rng = np.random.default_rng(1)
    shift = rng.normal(size=32)
    U32s = [(c + 4.0 * shift) / np.linalg.norm(c + 4.0 * shift, axis=1, keepdims=True) for c in cl]   # a big common mean
    arms = arm_clouds([u.astype(np.float32) for u in U32s], "planted", ids)
    n_u = len(m1d.keep_dedup(ids))
    unit = all(np.allclose(np.linalg.norm(C, axis=1), 1.0, atol=1e-5) for a in arms.values() for C in a)
    sizes = {a: len(arms[a][0]) for a in arms}
    self_centred = [c2_aniso.centred(U.astype(np.float32)[m1d.keep_dedup(ids)]) for U in U32s]
    differs = float(np.max(np.abs(arms["dedup_fc"][2] - self_centred[2])))
    ok = {"unit_rows": bool(unit), "sizes": sizes["full"] == len(ids) and all(sizes[a] == n_u for a in ("dedup_fc", "sub", "head")),
          "dedup_fc_differs_from_self_centred": differs > 1e-2}
    if not all(ok.values()):
        raise Refused(f"planted checks (K3) fail: {ok}; sizes {sizes}, difference {differs}")
    return {"checks": ok, "sizes": sizes, "dedup_fc_vs_self_centred_max_abs": differs}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
