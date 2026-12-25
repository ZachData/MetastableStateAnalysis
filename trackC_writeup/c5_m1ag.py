"""C5 M1ag (X3t): an edit-matched placebo for C5 M1y's step-4000 attention windows (`design-C5m1ag.md`, frozen before
any code or output).

    HF_HOME=… python -m trackC_writeup.c5_m1ag run --out <dir> --seeds 0   (and --seeds 1 4 with the HDD cache)
    python -m trackC_writeup.c5_m1ag read --out <dir>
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
from trackC_writeup import c5_m1aa as m1aa
from trackC_writeup import c5_m1u as m1u
from trackC_writeup import c5_m1y as m1y
from trackC_writeup import c5_m1z as m1z

SEEDS = (0, 1, 4)
STEPS = (4000,)
DRAWS = 8
WINDOWS = {"A3-6": ("A", (3, 6)), "A0-6": ("A", (0, 6))}
FRAMES = ("raw", "cen")
L = 24
LOCAL_REL, NOTLOCAL_REL = 0.25, 0.5          # placed (design "Statistic and reading": M1aa's LOCAL_REL, M1ad's PLC_HIGH)
K5_REL, K8_TOL, RHO_MIN = 1e-4, 1e-6, 0.45     # placed (design "Known answers")
ROUND = 7
M1AA = DATA / "trackC" / "c5m1aa" / "2026-12-13"


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1ag.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


# ---------------------------------------------------------------- pure

def scale_for(mode: str, e_plc: np.ndarray, target_sum: float, target_mean: float) -> float:
    """s_l: "T" makes the placebo's summed relative edit equal the real one's; "E" its mean; "1" is M1aa's copy."""
    if mode == "1":
        return 1.0
    tot = float(np.sum(e_plc))
    if not tot > 0:
        raise Refused(f"placebo edit sum {tot}")
    if mode == "T":
        return target_sum / tot
    if mode == "E":
        return target_mean / (tot / len(e_plc))
    raise Refused(f"mode {mode}")


def draw_label(r_real: float, r_plc: float) -> str:
    if abs(r_plc) < LOCAL_REL * r_real:
        return "local"
    if abs(r_plc) >= NOTLOCAL_REL * r_real:
        return "not local"
    return "in between"


def window_reading(labels: list) -> tuple:
    n = {k: labels.count(k) for k in ("local", "in between", "not local")}
    lab = next((k for k, v in n.items() if v == len(labels)), "draw-dependent")
    return lab, n


# ---------------------------------------------------------------- the pass (GPU)

def run_scaled(model, enc, device, arm, window, mem, first, mode, targets=None):
    """One pass: at each hooked layer the members' outputs move toward their first member's by s_l (``mode``).
    Returns (hidden states, per-layer {sum, mean, s, realised sum}). ``targets``: per layer (sum, mean) of the real run."""
    import torch
    rows, hooks = [], []
    memt, firstt = torch.as_tensor(mem, device=device), torch.as_tensor(first, device=device)
    lo, hi = window
    for i, l in enumerate(range(lo, hi)):
        mod = model.gpt_neox.layers[l].attention if arm == "A" else model.gpt_neox.layers[l].mlp

        def patch(m, inp, out, i=i):
            o = out[0] if isinstance(out, tuple) else out
            d = o[0, firstt] - o[0, memt]
            e = (d.norm(dim=-1) / o[0, memt].norm(dim=-1).clamp_min(1e-12)).double().cpu().numpy()
            ts, tm = targets[i] if targets is not None else (None, None)
            s = scale_for(mode, e, ts, tm)
            new = o.clone()
            new[0, memt] = o[0, firstt] if mode == "1" else o[0, memt] + s * d    # "1": the copy, exactly (M1y's)
            got = ((new[0, memt] - o[0, memt]).norm(dim=-1) / o[0, memt].norm(dim=-1).clamp_min(1e-12)).double().sum()
            rows.append({"sum": float(e.sum()), "mean": float(e.mean()), "s": float(s), "realised_sum": float(got)})
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        hooks.append(mod.register_forward_hook(patch))
    try:
        with torch.no_grad():
            o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    finally:
        for h in hooks:
            h.remove()
    return [h[0].detach() for h in o.hidden_states], rows


def one_pass(model, tok, prompt: str, pidx: int, device, seed: int, step: int) -> dict:
    from core.config import PROMPTS
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    n = len(ids)
    iu, ju, _ = m1u.same_pairs(ids)
    memr, firstr = m1y.member_index(ids)
    real_groups = m1y.groups_of(ids)
    base = m1y.run_patched(model, enc, device, None, None, None)
    ident = m1y.run_patched(model, enc, device, np.eye(n, dtype=np.float32), "A", (0, L))
    braw, bcen, bmu = m1y.pair_cos(base, iu, ju)
    rd = lambda a: np.round(np.asarray(a, float), ROUND).tolist()
    rec = {"prompt": prompt, "n": n, "i": iu.tolist(), "j": ju.tolist(),
           "n_real_members": int(sum(len(g) - 1 for g in real_groups)),
           "k2_identity_max_abs": max(float((a - b).abs().max()) for a, b in zip(base, ident)),
           "base_raw_all": [rd(braw[t]) for t in range(1, L + 1)], "base": {"raw": rd(braw[L]), "cen": rd(bcen[L])},
           "real": {}, "draws": []}
    targets = {}
    for key, (arm, win) in WINDOWS.items():
        hs, rows = run_scaled(model, enc, device, arm, win, memr, firstr, "1")
        raw, cen, _ = m1y.pair_cos(hs, iu, ju, base_mu=bmu, states=[L])
        rec["real"][key] = {"raw": rd(raw[L]), "cen": rd(cen[L]), "layers": rows}
        targets[key] = [(r["sum"], r["mean"]) for r in rows]
    for d in range(DRAWS):
        rng = np.random.default_rng([seed * 100003 + step, pidx, d])
        pg, skipped = m1aa.placebo_groups_random(ids, rng)
        Pp, memp, firstp = m1z.matrix_of(pg, n)
        flat = sorted(int(x) for g in pg for x in g)
        dr = {"n_placebo_members": int(len(memp)), "skipped_groups": skipped,
              "k4_overlap": bool(set(flat) & set(int(x) for g in real_groups for x in g)),
              "k4_dup_ids": bool(any(len({ids[int(x)] for x in g}) < len(g) for g in pg))}
        for key, (arm, win) in WINDOWS.items():
            dr[key] = {}
            for mode in ("1", "T", "E"):
                hs, rows = run_scaled(model, enc, device, arm, win, memp, firstp, mode, targets[key])
                raw, cen, _ = m1y.pair_cos(hs, iu, ju, base_mu=bmu, states=[L])
                dr[key][mode] = {"raw": rd(raw[L]), "cen": rd(cen[L]), "layers": rows}
        rec["draws"].append(dr)
    return rec


def check_populated(rec: dict) -> None:
    if not len(rec["i"]) or len(rec["draws"]) != DRAWS:
        raise Refused(f"{rec.get('prompt')}: no pairs or {len(rec['draws'])} draws")
    parts = [rec["real"][k] for k in WINDOWS] + [dr[k][m] for dr in rec["draws"] for k in WINDOWS for m in ("1", "T", "E")]
    for part in parts:
        for fr in FRAMES:
            a = np.asarray(part[fr], float)
            if a.shape != (len(rec["i"]),) or not np.all(np.isfinite(a)) or np.abs(a).max() > 1 + 1e-5:
                raise Refused(f"{rec.get('seed')} {rec.get('prompt')} {fr}: {a.shape}")
        if not all(np.isfinite(r["sum"]) and r["sum"] > 0 for r in part["layers"]):
            raise Refused(f"{rec.get('prompt')}: an edit size is not positive")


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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1ag.md", "code": code_sha(), "seeds": list(SEEDS),
                 "steps": list(STEPS), "draws": DRAWS, "windows": {k: [v[0], list(v[1])] for k, v in WINDOWS.items()},
                 "prompts": list(V1), "dtype": "float32", "tf32": False, "hf_home": os.environ.get("HF_HOME", "")},
                 require=["steps"])
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    t0, first = time.time(), True
    for seed in a.seeds:
        (out / f"seed{seed}" / "records").mkdir(parents=True, exist_ok=True)
        for step in STEPS:
            todo = [(k, p) for k, p in enumerate(V1) if not rec_path(out, seed, step, p).exists()]
            if not todo:
                continue
            model = from_pretrained_eager(GPTNeoXForCausalLM, repo_for(seed), revision=f"step{step}",
                                          torch_dtype=torch.float32).to(device).eval()
            for k, p in todo:
                rec = one_pass(model, tok, p, k, device, seed, step)
                rec.update(seed=seed, step=step, code=code_sha())
                check_populated(rec)
                write_record(rec_path(out, seed, step, p), rec, require=["base"], indent=None)
                if first:
                    s = [r["s"] for r in rec["draws"][0]["A3-6"]["T"]["layers"]]
                    print(f"first record populated: seed {seed} step {step} {p} pairs {len(rec['i'])} draws "
                          f"{len(rec['draws'])} identity {rec['k2_identity_max_abs']:.1e} s_T(A3-6, draw 0) "
                          f"{[round(x, 3) for x in s]}", flush=True)       # no cosine or R printed (unread)
                    first = False
            del model
            torch.cuda.empty_cache()
        print(f"seed {seed} done ({time.time() - t0:.0f} s)", flush=True)
    return 0


# ---------------------------------------------------------------- read (CPU)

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
                if r.get("code") != code_sha():
                    raise Refused(f"{f}: made by code {r.get('code')}")
                M[(seed, s, p)] = r
    return M


def known_answers(M: dict) -> dict:
    k1 = k2 = k3 = k5 = k8 = 0.0
    k6_min = 99
    pooled = {(sd, st, d): [0, 0] for sd in SEEDS for st in STEPS for d in range(DRAWS)}
    for (seed, s, p), r in M.items():
        ref = json.loads(m1u.rec_path(m1aa.M1U, seed, s, p).read_text())
        if ref["i"] != r["i"] or ref["j"] != r["j"]:
            raise Refused(f"{seed} {s} {p}: pair set differs from C5 M1u's")
        k1 = max(k1, float(np.abs(np.asarray(ref["G_raw"])[1:L + 1] - np.asarray(r["base_raw_all"])).max()))
        k2 = max(k2, r["k2_identity_max_abs"])
        aa = json.loads(m1aa.rec_path(M1AA, seed, s, p).read_text())
        for d, dr in enumerate(r["draws"]):
            if dr["k4_overlap"] or dr["k4_dup_ids"]:
                raise Refused(f"K4 fails at {seed} {s} {p} draw {d}")
            pooled[(seed, s, d)][0] += dr["n_placebo_members"]
            pooled[(seed, s, d)][1] += r["n_real_members"]
            for key in WINDOWS:
                for fr in FRAMES:
                    k8 = max(k8, float(np.abs(np.asarray(dr[key]["1"][fr]) - np.asarray(aa["draws"][d][key][fr])).max()))
                tgt = r["real"][key]["layers"]
                for mode, which in (("T", "sum"), ("E", "mean")):
                    rows = dr[key][mode]["layers"]
                    n_m = dr["n_placebo_members"]
                    for t, rw in zip(tgt, rows):
                        got = rw["realised_sum"] if which == "sum" else rw["realised_sum"] / max(n_m, 1)
                        k5 = max(k5, abs(got - t[which]) / t[which])
        for key in WINDOWS:
            k6_min = min(k6_min, len({json.dumps(dr[key]["T"]["raw"]) for dr in r["draws"]}))
    rho_min = min(a / b for a, b in pooled.values())
    for seed in SEEDS:
        for s in STEPS:
            for key, (arm, win) in WINDOWS.items():
                for fr in FRAMES:
                    mine = np.median(np.concatenate([np.asarray(M[(seed, s, p)]["real"][key][fr]) for p in V1]))
                    theirs = np.median(np.concatenate([np.asarray(json.loads(m1y.rec_path(m1aa.M1Y, seed, s, p).read_text())["runs"][key][fr]["24"]) for p in V1]))
                    k3 = max(k3, abs(float(mine - theirs)))
    if k1 > 1e-5 or k2 > 0 or k3 > 1e-6 or rho_min < RHO_MIN or k5 > K5_REL or k6_min < 2 or k8 > K8_TOL:
        raise Refused(f"known answers fail: K1 {k1:.2e}, K2 {k2:.2e}, K3 {k3:.2e}, K4 rho {rho_min:.3f}, "
                      f"K5 {k5:.2e}, K6 {k6_min}, K8 {k8:.2e}")
    return {"K1_baseline_vs_c5m1u": k1, "K2_identity": k2, "K3_real_vs_c5m1y": k3, "K4_min_rho": rho_min,
            "K5_matched_edit_worst_rel": k5, "K6_min_distinct_T_arrays": k6_min, "K8_plc1_vs_c5m1aa": k8}


def cell(M: dict, seed: int, step: int) -> dict:
    out = {}
    pooled = lambda part_of, fr: float(np.median(np.concatenate([np.asarray(part_of(M[(seed, step, p)])[fr]) for p in V1])))
    for fr in FRAMES:
        bm = pooled(lambda r: r["base"], fr)
        R = lambda g: (g - bm) / max(1.0 - bm, 1e-12)
        out[fr] = {"base_median": bm}
        for key in WINDOWS:
            rr = R(pooled(lambda r: r["real"][key], fr))
            row = {"R_real": rr}
            for mode in ("1", "T", "E"):
                row[f"R_{mode}"] = [R(pooled(lambda r, d=d: r["draws"][d][key][mode], fr)) for d in range(DRAWS)]
            row["labels_T"] = [draw_label(rr, x) for x in row["R_T"]]
            row["labels_E"] = [draw_label(rr, x) for x in row["R_E"]]
            out[fr][key] = row
    for key in WINDOWS:
        s = [l["s"] for p in V1 for dr in M[(seed, step, p)]["draws"] for l in dr[key]["T"]["layers"]]
        out.setdefault("s_T", {})[key] = [float(np.min(s)), float(np.median(s)), float(np.max(s))]
    return out


def read(a) -> int:
    out = Path(a.out)
    M = load(out)
    ka = known_answers(M)
    res = {"known_answers": ka, "code": code_sha(), "cells": {}, "reading": {}, "beside_E": {}}
    for s in STEPS:
        res["cells"][str(s)] = {str(sd): cell(M, sd, s) for sd in SEEDS}
        for key in WINDOWS:
            labsT = [x for c in res["cells"][str(s)].values() for fr in FRAMES for x in c[fr][key]["labels_T"]]
            labsE = [x for c in res["cells"][str(s)].values() for fr in FRAMES for x in c[fr][key]["labels_E"]]
            res["reading"][f"{s}_{key}"] = window_reading(labsT)
            res["beside_E"][f"{s}_{key}"] = window_reading(labsE)
    res["populated_check"] = [res["cells"]["4000"]["0"]["cen"][k]["R_real"] for k in WINDOWS]
    write_record(out / "results.json", res, require=["populated_check"])
    print(json.dumps(ka))
    for k, v in res["reading"].items():
        print("READING (plcT)", k, v, "| beside plcE:", res["beside_E"][k])
    for s, cs in res["cells"].items():
        for sd, c in cs.items():
            for key in WINDOWS:
                for fr in FRAMES:
                    r = c[fr][key]
                    print(f"step {s} seed {sd} {fr} {key}: R real {r['R_real']:.3f} | plc1 med {np.median(r['R_1']):+.3f} | "
                          f"plcT {min(r['R_T']):+.3f}…{max(r['R_T']):+.3f} | plcE med {np.median(r['R_E']):+.3f} | s_T {[round(x, 2) for x in c['s_T'][key]]}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
