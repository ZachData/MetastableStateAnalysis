"""C5 M1z: a placebo for C5 M1y's patch (`design-C5m1z.md`, frozen before any code or output).

    HF_HOME=… python -m trackC_writeup.c5_m1z run --out <dir> --seeds 0   (and --seeds 1 4 with the HDD cache)
    python -m trackC_writeup.c5_m1z read --out <dir>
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
from trackC_writeup import c5_m1y as m1y

SEEDS = (0, 1, 4)
STEPS = (512, 1000, 4000)
WINDOWS = {"A3-6": ("A", (3, 6)), "A0-6": ("A", (0, 6)), "M6-24": ("M", (6, 24))}
FRAMES = ("raw", "cen")
L = 24
LOCAL_ABS, LOCAL_REL, NEC_R = 0.10, 0.25, 0.4      # placed, not calibrated (design "Reading")
RHO_MIN = 0.5                                       # placed after seeing 0.57 (design revision note 1)
M1U = DATA / "trackC" / "c5m1u" / "2026-12-13"
M1Y = DATA / "trackC" / "c5m1y" / "2026-12-13"


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1z.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


def placebo_groups(ids, rng) -> tuple:
    """For each real group of c members, c positions ≥ 1 in no real group, with distinct ids (design "The placebo"). Returns (groups, n_skipped)."""
    real = m1y.groups_of(ids)
    taken = set(int(x) for g in real for x in g)
    ids = np.asarray(ids)
    out, skipped = [], 0
    for g in real:
        cand = [p for p in range(1, len(ids)) if p not in taken]
        rng.shuffle(cand)
        pick, seen = [], set()
        for p in cand:
            if ids[p] not in seen:
                pick.append(p)
                seen.add(ids[p])
            if len(pick) == len(g):
                break
        if len(pick) < len(g):
            skipped += 1
            continue
        for p in pick:
            taken.add(p)
        out.append(np.array(sorted(pick), int))
    return out, skipped


def matrix_of(groups, n) -> tuple:
    P = np.eye(n, dtype=np.float32)
    mem, first = [], []
    for pos in groups:
        for a in pos[1:]:
            P[a, :] = 0.0
            P[a, pos[0]] = 1.0
            mem.append(int(a))
            first.append(int(pos[0]))
    return P, np.array(mem, int), np.array(first, int)


def one_pass(model, tok, prompt: str, pidx: int, device, seed: int, step: int) -> dict:
    from core.config import PROMPTS
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    n = len(ids)
    iu, ju, _ = m1u.same_pairs(ids)
    Preal = m1y.first_member_matrix(ids)
    memr, firstr = m1y.member_index(ids)
    rng = np.random.default_rng([seed * 100003 + step, pidx])
    pgroups, skipped = placebo_groups(ids, rng)
    Pplc, memp, firstp = matrix_of(pgroups, n)
    real_groups = m1y.groups_of(ids)
    base = m1y.run_patched(model, enc, device, None, None, None)
    ident = m1y.run_patched(model, enc, device, np.eye(n, dtype=np.float32), "A", (0, L))
    rec = {"prompt": prompt, "n": n, "ids": ids, "i": iu.tolist(), "j": ju.tolist(), "k2_identity_max_abs": max(float((a - b).abs().max()) for a, b in zip(base, ident)),
           "n_real_members": int(sum(len(g) - 1 for g in real_groups)), "n_placebo_members": int(len(memp)), "skipped_groups": skipped,
           "k5_overlap": bool(set(int(x) for g in pgroups for x in g) & set(int(x) for g in real_groups for x in g)),
           "k5_dup_ids": bool(any(len(set(ids[int(x)] for x in g)) < len(g) for g in pgroups))}
    braw, bcen, bmu = m1y.pair_cos(base, iu, ju)
    rec["base_raw_all"] = [braw[t].tolist() for t in range(1, L + 1)]
    rec["base"] = {"raw": braw[L].tolist(), "cen": bcen[L].tolist()}
    rec["real"], rec["placebo"], rec["k4_placebo_max_abs"] = {}, {}, 0.0
    for key, (arm, win) in WINDOWS.items():
        hs = m1y.run_patched(model, enc, device, Preal, arm, win, memr, firstr)
        raw, cen, _ = m1y.pair_cos(hs, iu, ju, base_mu=bmu, states=[L])
        rec["real"][key] = {"raw": raw[L].tolist(), "cen": cen[L].tolist()}
        cap = []
        hs = m1y.run_patched(model, enc, device, Pplc, arm, win, memp, firstp, capture=cap)
        raw, cen, _ = m1y.pair_cos(hs, iu, ju, base_mu=bmu, states=[L])
        rec["placebo"][key] = {"raw": raw[L].tolist(), "cen": cen[L].tolist()}
        rec["k4_placebo_max_abs"] = max(rec["k4_placebo_max_abs"], max(cap) if cap else 0.0)
    return rec


def check_populated(rec: dict) -> None:
    if not len(rec["i"]):
        raise Refused(f"{rec.get('prompt')}: no pairs")
    for part in ("real", "placebo"):
        for key in WINDOWS:
            for fr in FRAMES:
                a = np.asarray(rec[part][key][fr], float)
                if a.shape != (len(rec["i"]),) or not np.all(np.isfinite(a)) or np.abs(a).max() > 1 + 1e-5:
                    raise Refused(f"{rec.get('seed')} {rec.get('step')} {rec.get('prompt')} {part} {key} {fr}: {a.shape}")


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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1z.md", "code": code_sha(), "seeds": list(SEEDS), "steps": list(STEPS), "windows": {k: [v[0], list(v[1])] for k, v in WINDOWS.items()},
                 "prompts": list(V1), "dtype": "float32", "tf32": False, "hf_home": os.environ.get("HF_HOME", "")}, require=["steps"])
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    t0, first_print = time.time(), True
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
                write_record(rec_path(out, seed, step, p), rec, require=["base"], indent=None)
                if first_print:
                    g = lambda x: float(np.median(x))
                    print(f"first record populated: seed {seed} step {step} {p} pairs {len(rec['i'])} real members {rec['n_real_members']} placebo members {rec['n_placebo_members']} skipped {rec['skipped_groups']} "
                          f"centred median at 24: base {g(rec['base']['cen']):.3f} " + " ".join(f"{w}: real {g(rec['real'][w]['cen']):.3f} placebo {g(rec['placebo'][w]['cen']):.3f}" for w in WINDOWS), flush=True)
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
    k1, k2, k3, k4 = 0.0, 0.0, 0.0, 0.0
    skipped, real_n, plc_n = 0, 0, 0
    for (seed, s, p), r in M.items():
        ref = json.loads(m1u.rec_path(M1U, seed, s, p).read_text())
        if ref["i"] != r["i"] or ref["j"] != r["j"]:
            raise Refused(f"{seed} {s} {p}: pair set differs from C5 M1u's")
        k1 = max(k1, float(np.abs(np.asarray(ref["G_raw"])[1:L + 1] - np.asarray(r["base_raw_all"])).max()))
        k2 = max(k2, r["k2_identity_max_abs"])
        k4 = max(k4, r["k4_placebo_max_abs"])
        if r["k5_overlap"] or r["k5_dup_ids"]:
            raise Refused(f"K5 fails at {seed} {s} {p}: placebo overlap {r['k5_overlap']}, duplicate ids {r['k5_dup_ids']}")
        skipped += r["skipped_groups"]
        real_n += r["n_real_members"]
        plc_n += r["n_placebo_members"]
    for seed in SEEDS:                                      # K3: the real patch reproduces C5 M1y's pooled medians at state 24
        for s in STEPS:
            for key in WINDOWS:
                key_y = f"{WINDOWS[key][0]}{WINDOWS[key][1][0]}-{WINDOWS[key][1][1]}"
                for fr in FRAMES:
                    mine = np.median(np.concatenate([np.asarray(M[(seed, s, p)]["real"][key][fr]) for p in V1]))
                    theirs = np.median(np.concatenate([np.asarray(json.loads(m1y.rec_path(M1Y, seed, s, p).read_text())["runs"][key_y][fr]["24"]) for p in V1]))
                    k3 = max(k3, abs(float(mine - theirs)))
    if real_n == 0 or plc_n < RHO_MIN * real_n:      # restated in the design's revision note 1 (0.9 was unreachable: the free pool is ≈ half the real members)
        raise Refused(f"K5 fails: placebo members {plc_n} against real members {real_n}")
    if k1 > 1e-5 or k2 > 0 or k3 > 1e-6 or k4 > 0:
        raise Refused(f"known answers fail: K1 {k1:.2e} (1e-5), K2 {k2:.2e} (0), K3 real patch vs C5 M1y {k3:.2e} (1e-6), K4 placebo members vs first {k4:.2e} (0)")
    return {"K1_baseline_cos_vs_c5m1u_worst": k1, "K2_identity_patch_max_abs": k2, "K3_real_patch_vs_c5m1y_worst": k3, "K4_placebo_members_equal_first_max_abs": k4,
            "K5_placebo_members": plc_n, "K5_real_members": real_n, "K5_skipped_groups": skipped}


def cell(M: dict, seed: int, step: int) -> dict:
    out = {}
    rho = sum(M[(seed, step, p)]["n_placebo_members"] for p in V1) / sum(M[(seed, step, p)]["n_real_members"] for p in V1)
    for fr in FRAMES:
        base = np.concatenate([np.asarray(M[(seed, step, p)]["base"][fr]) for p in V1])
        bm = float(np.median(base))
        out[fr] = {"base_median": bm, "rho": rho}
        for key in WINDOWS:
            row = {}
            for part in ("real", "placebo"):
                g = np.concatenate([np.asarray(M[(seed, step, p)][part][key][fr]) for p in V1])
                row[part + "_median"] = float(np.median(g))
                row["R_" + part] = (float(np.median(g)) - bm) / max(1.0 - bm, 1e-12)
            out[fr][key] = row
    return out


def reading(cells: dict, key: str) -> str:
    """Per window, over every (seed, step, frame) cell (design "Reading", size-scaled by rho: revision note 1)."""
    not_local, all_local = False, True
    for s in cells.values():
        for c in s.values():
            for fr in FRAMES:
                row, rho = c[fr][key], c[fr].get("rho", 1.0)
                p, rr = abs(row["R_placebo"]), row["R_real"]
                if rr >= NEC_R and p / rho >= LOCAL_REL * rr:
                    not_local = True
                if not (p < LOCAL_ABS and (rr < NEC_R or p / rho < LOCAL_REL * rr)):
                    all_local = False
    return "not local" if not_local else "local" if all_local else "in between"


def read(a) -> int:
    out = Path(a.out)
    M = load(out)
    ka = known_answers(M)
    res = {"known_answers": ka, "code": code_sha(), "cells": {}, "reading": {}}
    for s in STEPS:
        res["cells"][str(s)] = {str(sd): cell(M, sd, s) for sd in SEEDS}
    for key in WINDOWS:
        res["reading"][key] = reading(res["cells"], key)
    res["populated_check"] = [res["cells"]["1000"]["0"]["cen"][k]["real_median"] for k in WINDOWS]
    write_record(out / "results.json", res, require=["populated_check"])
    print(json.dumps(ka))
    for k, v in res["reading"].items():
        print("READING", k, v)
    for s, cs in res["cells"].items():
        for fr in FRAMES:
            for sd, c in cs.items():
                print("step", s, fr, "seed", sd, "base@24 %.3f" % c[fr]["base_median"], " ".join(f"{k}: real R {c[fr][k]['R_real']:.2f} placebo R {c[fr][k]['R_placebo']:+.3f}" for k in WINDOWS))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS), help="run only: which seeds to pass (read reads all of SEEDS)")
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
