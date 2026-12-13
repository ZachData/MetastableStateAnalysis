"""C5 M1ad: do the C5 M1y patches remove the energy break's drops? (`design-C5m1ad.md`, frozen before any code or output).

    HF_HOME=… python -m trackC_writeup.c5_m1ad run --out <dir> --seeds 0   (and --seeds 1 4 with the HDD cache)
    python -m trackC_writeup.c5_m1ad read --out <dir>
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
from trackC_writeup import c5_m1aa as m1aa
from trackC_writeup import c5_m1x as m1x
from trackC_writeup import c5_m1y as m1y
from trackC_writeup import c5_m1z as m1z
from trackC_writeup.c5_m1_moments import drop_split, energy

SEEDS = (0, 1, 4)
STEPS = (512, 1000)
DRAWS = 3
WINDOWS = {"A0-6": ("A", (0, 6)), "M6-24": ("M", (6, 24))}
FRAMES = ("raw", "cen")
BETAS = (1.0, 3.5)
THIN = 10                                    # placed: M1x's (design "Statistics" E3)
RM_MOST, RM_LEAST, PLC_LOW, PLC_HIGH = 0.5, 0.25, 0.25, 0.5          # placed (design "Reading")
K1_TOL, RHO_MIN = 1e-5, 0.45                  # placed (clarification 1; M1aa's revision note 2)
M1X = DATA / "trackC" / "c5m1x" / "2026-12-13"


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1ad.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


def moments_of(hs) -> dict:
    """(25, K) moments of the unit-sphere cloud of every state, raw and centred (M1x's functions)."""
    import torch
    from core.models import layernorm_to_sphere
    raw, cen = [], []
    for h in hs:
        U32 = layernorm_to_sphere(h.to(torch.float32).cpu()).numpy()
        raw.append(m1x.moments((U32 @ U32.T).astype(np.float64)))
        cen.append(m1x.cloud_moments(c2_aniso.centred(U32)))
    return {"raw": raw, "cen": cen}


def one_pass(model, tok, prompt: str, pidx: int, device, seed: int, step: int) -> dict:
    from core.config import PROMPTS
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    n = len(ids)
    Preal = m1y.first_member_matrix(ids)
    memr, firstr = m1y.member_index(ids)
    real_groups = m1y.groups_of(ids)
    base = m1y.run_patched(model, enc, device, None, None, None)
    ident = m1y.run_patched(model, enc, device, np.eye(n, dtype=np.float32), "A", (0, 24))
    rec = {"prompt": prompt, "n": n, "n_real_members": int(sum(len(g) - 1 for g in real_groups)), "k2_identity_max_abs": max(float((a - b).abs().max()) for a, b in zip(base, ident)),
           "variants": {"base": moments_of(base)}, "placebo_members": [], "k3_max_abs": 0.0, "k4_bad": False}
    for key, (arm, win) in WINDOWS.items():
        cap = []
        hs = m1y.run_patched(model, enc, device, Preal, arm, win, memr, firstr, capture=cap)
        rec["variants"][f"real_{key}"] = moments_of(hs)
        rec["k3_max_abs"] = max(rec["k3_max_abs"], max(cap) if cap else 0.0)
    for d in range(DRAWS):
        rng = np.random.default_rng([seed * 100003 + step, pidx, d])
        pg, _ = m1aa.placebo_groups_random(ids, rng)
        Pp, memp, firstp = m1z.matrix_of(pg, n)
        flat = {int(x) for g in pg for x in g}
        rec["k4_bad"] = bool(rec["k4_bad"] or (flat & {int(x) for g in real_groups for x in g}) or any(len({ids[int(x)] for x in g}) < len(g) for g in pg))
        rec["placebo_members"].append(int(len(memp)))
        for key, (arm, win) in WINDOWS.items():
            cap = []
            hs = m1y.run_patched(model, enc, device, Pp, arm, win, memp, firstp, capture=cap)
            rec["variants"][f"plc{d}_{key}"] = moments_of(hs)
            rec["k3_max_abs"] = max(rec["k3_max_abs"], max(cap) if cap else 0.0)
    return rec


def check_populated(rec: dict) -> None:
    for v, mm in rec["variants"].items():
        for fr in FRAMES:
            m = np.asarray(mm[fr], float)
            if m.shape != (25, 24) or not np.all(np.isfinite(m)) or np.abs(m).max() > 1 + 1e-9 or np.any(m[:, 1::2] < -1e-12):
                raise Refused(f"{rec.get('seed')} {rec.get('step')} {rec.get('prompt')} {v} {fr}: {m.shape}")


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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1ad.md", "code": code_sha(), "seeds": list(SEEDS), "steps": list(STEPS), "draws": DRAWS,
                 "windows": {k: [v[0], list(v[1])] for k, v in WINDOWS.items()}, "prompts": list(V1), "dtype": "float32", "tf32": False, "hf_home": os.environ.get("HF_HOME", "")}, require=["steps"])
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    t0, first = time.time(), True
    for seed in a.seeds:
        (out / f"seed{seed}" / "records").mkdir(parents=True, exist_ok=True)
        for step in STEPS:
            todo = [(k, p) for k, p in enumerate(V1) if not rec_path(out, seed, step, p).exists()]
            if not todo:
                continue
            model = from_pretrained_eager(GPTNeoXForCausalLM, repo_for(seed), revision=f"step{step}", torch_dtype=torch.float32).to(device).eval()
            for k, p in todo:
                rec = one_pass(model, tok, p, k, device, seed, step)
                rec.update(seed=seed, step=step, code=code_sha())
                check_populated(rec)
                write_record(rec_path(out, seed, step, p), rec, require=["variants"], indent=None)
                if first:
                    e = lambda v, fr: energy(np.asarray(rec["variants"][v][fr]), 3.5)
                    print(f"first record populated: seed {seed} step {step} {p} n {rec['n']} variants {len(rec['variants'])} identity {rec['k2_identity_max_abs']:.1e} "
                          f"E3.5 raw state 24 base {e('base', 'raw')[24]:.4f} real A0-6 {e('real_A0-6', 'raw')[24]:.4f}", flush=True)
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
    k1, k2, k3, nv = 0.0, 0.0, 0.0, 0
    plc, real = {}, {}
    for (seed, s, p), r in M.items():
        ref = json.loads((M1X / f"seed{seed}" / "records" / f"step{s}_{p}.json").read_text())
        for fr in FRAMES:
            for beta in BETAS:
                e, eref = energy(np.asarray(r["variants"]["base"][fr]), beta), energy(np.asarray(ref["m_" + fr]), beta)
                k1 = max(k1, float(np.max(np.abs(e - eref) / np.abs(eref))))
                nv += int(len(drop_split(np.asarray(r["variants"]["base"][fr]), beta)) != len(drop_split(np.asarray(ref["m_" + fr]), beta)))
        k2, k3 = max(k2, r["k2_identity_max_abs"]), max(k3, r["k3_max_abs"])
        if r["k4_bad"]:
            raise Refused(f"K4 fails at {seed} {s} {p}: placebo overlaps the real groups or repeats an id")
        for d in range(DRAWS):
            plc[(seed, s, d)] = plc.get((seed, s, d), 0) + r["placebo_members"][d]
        real[(seed, s)] = real.get((seed, s), 0) + r["n_real_members"]
    rho_min = min(v / real[(sd, st)] for (sd, st, d), v in plc.items())
    if k1 > K1_TOL or nv or k2 > 0 or k3 > 0 or rho_min < RHO_MIN:
        raise Refused(f"known answers fail: K1 {k1:.2e} ({K1_TOL}), drop-count differences {nv}, K2 {k2:.2e}, K3 {k3:.2e}, K4 min rho {rho_min:.3f} (≥ {RHO_MIN})")
    return {"K1_baseline_E_vs_c5m1x_worst": k1, "K1_drop_count_differences": nv, "K2_identity_patch_max_abs": k2, "K3_patched_members_equal_first_max_abs": k3, "K4_min_rho": rho_min}


def drops_of(M: dict, seed: int, step: int, variant: str, fr: str, beta: float) -> tuple:
    n, S = 0, 0.0
    for p in V1:
        m = np.asarray(M[(seed, step, p)]["variants"][variant][fr])
        e = energy(m, beta)
        for d in drop_split(m, beta):
            n += 1
            S += -d["dE"] / abs(e[d["t"] - 1])
    return n, S


def label(rm_real: float, rm_plc: float) -> str:
    if rm_real < RM_LEAST:
        return "does not remove them"
    if rm_real >= RM_MOST and rm_plc <= PLC_LOW * rm_real:
        return "removes the drops"
    if rm_plc >= PLC_HIGH * rm_real:
        return "collateral"
    return "not separable"


def sentence(labels: list) -> str:
    for lab in dict.fromkeys(labels):
        if lab != "not read" and sum(x == lab for x in labels) >= 2:
            return lab
    return "not read" if all(l == "not read" for l in labels) else "mixed"


def cell(M: dict, seed: int, step: int, fr: str, beta: float, key: str) -> dict:
    nb, Sb = drops_of(M, seed, step, "base", fr, beta)
    nr, Sr = drops_of(M, seed, step, f"real_{key}", fr, beta)
    pl = [drops_of(M, seed, step, f"plc{d}_{key}", fr, beta) for d in range(DRAWS)]
    out = {"n_base": nb, "S_base": Sb, "n_real": nr, "S_real": Sr, "n_placebo": [x[0] for x in pl], "S_placebo": [x[1] for x in pl]}
    if nb < THIN:
        return {**out, "thin": True, "label": "not read"}
    rm_real = 1.0 - Sr / Sb
    rm_plc = float(np.median([1.0 - x[1] / Sb for x in pl]))
    return {**out, "thin": False, "Rm_real": rm_real, "Rm_placebo_median": rm_plc, "Rm_placebo": [1.0 - x[1] / Sb for x in pl], "label": label(rm_real, rm_plc)}


def read(a) -> int:
    out = Path(a.out)
    M = load(out)
    ka = known_answers(M)
    res = {"known_answers": ka, "code": code_sha(), "cells": {}, "sentences": {}, "headline": {}}
    for s in STEPS:
        for fr in FRAMES:
            for beta in BETAS:
                for key in WINDOWS:
                    cs = {str(sd): cell(M, sd, s, fr, beta, key) for sd in SEEDS}
                    res["cells"][f"{s}_{fr}_b{beta}_{key}"] = cs
                    res["sentences"][f"{s}_{fr}_b{beta}_{key}"] = sentence([c["label"] for c in cs.values()])
    for s in STEPS:
        for beta in BETAS:
            for key in WINDOWS:
                r, c = res["sentences"][f"{s}_raw_b{beta}_{key}"], res["sentences"][f"{s}_cen_b{beta}_{key}"]
                res["headline"][f"{s}_b{beta}_{key}"] = r if r == c else f"frames differ (raw {r}, centred {c})"
    nb = [c["n_base"] for cs in res["cells"].values() for c in cs.values()]
    for fr in FRAMES:                                       # K6 per frame (CodeRabbit round 4)
        if not any(not c["thin"] for k, cs in res["cells"].items() if f"_{fr}_" in k for c in cs.values()):
            raise Refused(f"K6 fails: every {fr} cell is thin")
    res["populated_check"] = [float(x) for x in nb]
    write_record(out / "results.json", res, require=["populated_check"])
    print(json.dumps(ka))
    for k, v in res["headline"].items():
        print("HEAD", k, v)
    for k, cs in res["cells"].items():
        print(k, res["sentences"][k], " | ".join(f"s{sd}: drops {c['n_base']}→{c['n_real']} (plc {c['n_placebo']}) " + ("thin" if c["thin"] else f"Rm real {c['Rm_real']:+.2f} plc {c['Rm_placebo_median']:+.2f}") for sd, c in cs.items()))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS), help="run only: which seeds to pass (read reads all of SEEDS)")
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
