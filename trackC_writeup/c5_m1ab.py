"""C5 M1ab: the parting of identical tokens at initialisation (`design-C5m1ab.md`, frozen before any code or output).

    HF_HOME=… python -m trackC_writeup.c5_m1ab run --out <dir> --seeds 0   (and --seeds 1 4 with the HDD cache)
    python -m trackC_writeup.c5_m1ab read --out <dir>
C5 M1u's `one_pass` and `check_populated` are reused; only the steps, the known answers and the reading are new.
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
from trackA_force.a5_seeds import TOKENIZER, repo_for
from trackC_writeup import c5_m1u as m1u

SEEDS = (0, 1, 4)
STEPS = (0, 4, 16, 32, 128)                  # new; 128 reproduces C5 M1u's records (K2)
LATER = (512, 1000, 4000, 143000)            # read from C5 M1u's records
FRAMES = ("raw", "cen")
T = 25
Q_MOST, Q_LEAST, MIN_FALL, EARLY_BAR = 0.5, 0.2, 0.05, 0.9      # placed, not calibrated (design "Reading", I3)
K2_TOL = 1e-5                                                    # placed: float32 GPU re-run of the same code path
M1U = DATA / "trackC" / "c5m1u" / "2026-12-13"


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1ab.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1ab.md", "code": code_sha(), "seeds": list(SEEDS), "steps": list(STEPS), "later_from_c5m1u": list(LATER),
                 "prompts": list(V1), "frames": list(FRAMES), "dtype": "float32", "tf32": False, "hf_home": os.environ.get("HF_HOME", "")}, require=["steps"])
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
                rec = m1u.one_pass(model, tok, p, device)
                rec.update(seed=seed, step=step, code=code_sha())
                m1u.check_populated(rec)
                write_record(rec_path(out, seed, step, p), rec, require=["G_cen"], indent=None)
                if first:
                    G = np.asarray(rec["G_raw"])
                    print(f"first record populated: seed {seed} step {step} {p} n {rec['n']} pairs {G.shape[1]} raw median G state 0 {np.median(G[0]):.4f}, 12 {np.median(G[12]):.3f}, 24 {np.median(G[24]):.3f}", flush=True)
                    first = False
            del model
            torch.cuda.empty_cache()
        print(f"seed {seed} done ({time.time() - t0:.0f} s)", flush=True)
    return 0


def load(out: Path) -> tuple:
    new, later = {}, {}
    for seed in SEEDS:
        for p in V1:
            for s in STEPS:
                f = rec_path(out, seed, s, p)
                if not f.exists():
                    raise Refused(f"{f}: missing")
                r = json.loads(f.read_text())
                m1u.check_populated(r)
                new[(seed, s, p)] = r
            for s in (128,) + LATER:
                r = json.loads(m1u.rec_path(M1U, seed, s, p).read_text())
                m1u.check_populated(r)
                later[(seed, s, p)] = r
    return new, later


def known_answers(new: dict, later: dict) -> dict:
    k1, k1c, k2 = 0.0, 0, 0.0
    for (seed, s, p), r in new.items():
        ref = later[(seed, 128, p)]
        if r["i"] != ref["i"] or r["j"] != ref["j"] or r["ids"] != ref["ids"]:
            raise Refused(f"{seed} {s} {p}: pair set differs from C5 M1u's")
        k1 = max(k1, float(np.abs(1.0 - np.asarray(r["G_raw"])[0]).max()))
        if s == 128:
            for fr in FRAMES:
                k2 = max(k2, float(np.abs(np.asarray(r["G_" + fr]) - np.asarray(ref["G_" + fr])).max()))
    if k1 > 1e-5 or k2 > K2_TOL:
        raise Refused(f"known answers fail: K1 state-0 {k1:.2e} (1e-5), K2 step-128 vs C5 M1u {k2:.2e} ({K2_TOL})")
    return {"K1_state0_worst": k1, "K2_step128_vs_c5m1u_worst": k2}


def pooled(M: dict, seed: int, step: int, fr: str) -> np.ndarray:
    return np.concatenate([np.asarray(M[(seed, step, p)]["G_" + fr]) for p in V1], axis=1)


def label(q) -> str:
    return "not read" if q is None else "mostly present at init" if q >= Q_MOST else "mostly learned" if q <= Q_LEAST else "partly"


def cell(new: dict, later: dict, seed: int, fr: str) -> dict:
    out = {"curve": {}, "final": {}, "early": {}, "Q": {}}
    series = {s: pooled(new, seed, s, fr) for s in STEPS}
    series.update({s: pooled(later, seed, s, fr) for s in LATER})
    for s, G in series.items():
        med = np.median(G, axis=1)
        out["curve"][str(s)] = [float(x) for x in med]
        out["final"][str(s)] = float(med[-1])
        below = np.where(med < EARLY_BAR)[0]
        out["early"][str(s)] = int(below[0]) if len(below) else None
    f0 = 1.0 - out["final"]["0"]
    for s in LATER:
        fall = 1.0 - out["final"][str(s)]
        out["Q"][str(s)] = None if fall < MIN_FALL else f0 / fall
    return out


def sentence(labels: list) -> str:
    for lab in dict.fromkeys(labels):
        if lab != "not read" and sum(x == lab for x in labels) >= 2:
            return lab
    return "not read" if all(l == "not read" for l in labels) else "mixed"


def read(a) -> int:
    out = Path(a.out)
    new, later = load(out)
    ka = known_answers(new, later)
    res = {"known_answers": ka, "code": code_sha(), "cells": {}, "sentences": {}, "headline": {}}
    for fr in FRAMES:
        cs = {str(sd): cell(new, later, sd, fr) for sd in SEEDS}
        res["cells"][fr] = cs
        for s in LATER:
            res["sentences"][f"{fr}_step{s}"] = sentence([label(c["Q"][str(s)]) for c in cs.values()])
    for s in LATER:
        r, c = res["sentences"][f"raw_step{s}"], res["sentences"][f"cen_step{s}"]
        res["headline"][f"step{s}"] = r if r == c else f"frames differ (raw {r}, centred {c})"
    res["populated_check"] = res["cells"]["cen"]["0"]["curve"]["0"]
    write_record(out / "results.json", res, require=["populated_check"])
    print(json.dumps(ka))
    for k, v in res["headline"].items():
        print("HEAD", k, v, "| raw:", res["sentences"]["raw_" + k], "| cen:", res["sentences"]["cen_" + k])
    for fr, cs in res["cells"].items():
        for sd, c in cs.items():
            print(fr, "seed", sd, "final G24 by step", {s: round(v, 3) for s, v in c["final"].items()}, "| Q", {s: (None if q is None else round(q, 2)) for s, q in c["Q"].items()},
                  "| early(<0.9)", c["early"], "| init curve@0,6,12,18,24", [round(c["curve"]["0"][t], 3) for t in (0, 6, 12, 18, 24)])
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS), help="run only: which seeds to pass (read reads all of SEEDS)")
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
