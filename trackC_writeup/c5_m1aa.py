"""C5 M1aa: the placebo's spread (eight draws) and its edit size (`design-C5m1aa.md`, frozen before any code or output).

    HF_HOME=… python -m trackC_writeup.c5_m1aa run --out <dir> --seeds 0   (and --seeds 1 4 with the HDD cache)
    python -m trackC_writeup.c5_m1aa read --out <dir>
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
from trackC_writeup import c5_m1z as m1z

SEEDS = (0, 1, 4)
STEPS = (1000, 4000)
DRAWS = 8
WINDOWS = m1z.WINDOWS
FRAMES = ("raw", "cen")
L = 24
LOCAL_ABS, LOCAL_REL, NEC_R, RHO_MIN = 0.10, 0.25, 0.4, 0.45     # placed (design "Reading"; RHO_MIN: revision note 2, after seeing 0.495)
EDIT_BIG, EDIT_SMALL = 1.25, 0.8                                    # placed (design "Reading")
ROUND = 7
M1U, M1Y = m1z.M1U, m1z.M1Y


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1aa.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


def placebo_groups_random(ids, rng) -> tuple:
    """M1z's rule with the real groups visited in a random order. Returns (groups, n_skipped)."""
    real = m1y.groups_of(ids)
    order = rng.permutation(len(real))
    taken = set(int(x) for g in real for x in g)
    ids = np.asarray(ids)
    out, skipped = [], 0
    for gi in order:
        g = real[int(gi)]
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
        taken.update(pick)
        out.append(np.array(sorted(pick), int))
    return out, skipped


def run_edit(model, enc, device, P, arm, window, mem, first, capture=None):
    """M1y's run_patched, plus the edit size: for each hooked layer, mean over members of ‖o_m − o_f‖ / ‖o_m‖ on the UNPATCHED output."""
    import torch
    edits, hooks = [], []
    Pt = torch.as_tensor(P, device=device)
    memt, firstt = torch.as_tensor(mem, device=device), torch.as_tensor(first, device=device)
    lo, hi = window
    for l in range(lo, hi):
        layer = model.gpt_neox.layers[l]
        mod = layer.attention if arm == "A" else layer.mlp

        def patch(m, inp, out, Pt=Pt):
            o = out[0] if isinstance(out, tuple) else out
            e = (o[0, memt] - o[0, firstt]).norm(dim=-1) / o[0, memt].norm(dim=-1).clamp_min(1e-12)
            edits.append(float(e.mean()))
            new = torch.einsum("ij,bjd->bid", Pt, o)
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        hooks.append(mod.register_forward_hook(patch))
        if capture is not None:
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
    return [h[0].detach() for h in o.hidden_states], float(np.mean(edits))


def one_pass(model, tok, prompt: str, pidx: int, device, seed: int, step: int) -> dict:
    from core.config import PROMPTS
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    n = len(ids)
    iu, ju, _ = m1u.same_pairs(ids)
    Preal = m1y.first_member_matrix(ids)
    memr, firstr = m1y.member_index(ids)
    real_groups = m1y.groups_of(ids)
    base = m1y.run_patched(model, enc, device, None, None, None)
    ident = m1y.run_patched(model, enc, device, np.eye(n, dtype=np.float32), "A", (0, L))
    braw, bcen, bmu = m1y.pair_cos(base, iu, ju)
    rd = lambda a: np.round(np.asarray(a, float), ROUND).tolist()
    rec = {"prompt": prompt, "n": n, "ids": ids, "i": iu.tolist(), "j": ju.tolist(), "n_real_members": int(sum(len(g) - 1 for g in real_groups)),
           "k2_identity_max_abs": max(float((a - b).abs().max()) for a, b in zip(base, ident)),
           "base_raw_all": [rd(braw[t]) for t in range(1, L + 1)], "base": {"raw": rd(braw[L]), "cen": rd(bcen[L])}, "real": {}, "draws": [], "k4_placebo_max_abs": 0.0}
    for key, (arm, win) in WINDOWS.items():
        hs, E = run_edit(model, enc, device, Preal, arm, win, memr, firstr)
        raw, cen, _ = m1y.pair_cos(hs, iu, ju, base_mu=bmu, states=[L])
        rec["real"][key] = {"raw": rd(raw[L]), "cen": rd(cen[L]), "E": E}
    hs, E2 = run_edit(model, enc, device, Preal, "A", WINDOWS["A3-6"][1], memr, firstr)
    rec["k7_E_real_repeat_diff"] = abs(E2 - rec["real"]["A3-6"]["E"])
    sets = set()
    for d in range(DRAWS):
        rng = np.random.default_rng([seed * 100003 + step, pidx, d])
        pg, skipped = placebo_groups_random(ids, rng)
        Pp, memp, firstp = m1z.matrix_of(pg, n)
        flat = sorted(int(x) for g in pg for x in g)
        sets.add(tuple(flat))
        dr = {"n_placebo_members": int(len(memp)), "skipped_groups": skipped, "positions_sha": hashlib.sha256(json.dumps(flat).encode()).hexdigest()[:12],
              "k5_overlap": bool(set(flat) & set(int(x) for g in real_groups for x in g)), "k5_dup_ids": bool(any(len({ids[int(x)] for x in g}) < len(g) for g in pg))}
        for key, (arm, win) in WINDOWS.items():
            cap = []
            hs, E = run_edit(model, enc, device, Pp, arm, win, memp, firstp, capture=cap)
            raw, cen, _ = m1y.pair_cos(hs, iu, ju, base_mu=bmu, states=[L])
            dr[key] = {"raw": rd(raw[L]), "cen": rd(cen[L]), "E": E}
            rec["k4_placebo_max_abs"] = max(rec["k4_placebo_max_abs"], max(cap) if cap else 0.0)
        rec["draws"].append(dr)
    rec["k6_distinct_sets"] = len(sets)
    return rec


def check_populated(rec: dict) -> None:
    if not len(rec["i"]) or len(rec["draws"]) != DRAWS:
        raise Refused(f"{rec.get('prompt')}: no pairs or {len(rec['draws'])} draws")
    for part in [rec["real"]] + rec["draws"]:
        for key in WINDOWS:
            for fr in FRAMES:
                a = np.asarray(part[key][fr], float)
                if a.shape != (len(rec["i"]),) or not np.all(np.isfinite(a)) or np.abs(a).max() > 1 + 1e-5:
                    raise Refused(f"{rec.get('seed')} {rec.get('step')} {rec.get('prompt')} {key} {fr}: {a.shape}")
            if not np.isfinite(part[key]["E"]) or part[key]["E"] <= 0:
                raise Refused(f"{rec.get('prompt')} {key}: edit size {part[key]['E']}")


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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1aa.md", "code": code_sha(), "seeds": list(SEEDS), "steps": list(STEPS), "draws": DRAWS,
                 "windows": {k: [v[0], list(v[1])] for k, v in WINDOWS.items()}, "prompts": list(V1), "dtype": "float32", "tf32": False, "hf_home": os.environ.get("HF_HOME", "")}, require=["steps"])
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
                    print(f"first record populated: seed {seed} step {step} {p} pairs {len(rec['i'])} draws {len(rec['draws'])} distinct position sets {rec['k6_distinct_sets']} "
                          f"E real {rec['real']['A3-6']['E']:.3f} placebo {rec['draws'][0]['A3-6']['E']:.3f} identity {rec['k2_identity_max_abs']:.1e}", flush=True)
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
    k1 = k2 = k3 = k4 = k7 = 0.0
    k6_min = 99
    pooled = {(sd, st, d): [0, 0] for sd in SEEDS for st in STEPS for d in range(DRAWS)}       # rho pooled over a cell's prompts (revision note 2)
    for (seed, s, p), r in M.items():
        ref = json.loads(m1u.rec_path(M1U, seed, s, p).read_text())
        if ref["i"] != r["i"] or ref["j"] != r["j"]:
            raise Refused(f"{seed} {s} {p}: pair set differs from C5 M1u's")
        k1 = max(k1, float(np.abs(np.asarray(ref["G_raw"])[1:L + 1] - np.asarray(r["base_raw_all"])).max()))
        k2, k4, k7 = max(k2, r["k2_identity_max_abs"]), max(k4, r["k4_placebo_max_abs"]), max(k7, r["k7_E_real_repeat_diff"])
        distinct = len({json.dumps(dr["A3-6"]["raw"]) for dr in r["draws"]})      # restated in the design's revision note 1 (position sets are the same when the pool is used up)
        k6_min = min(k6_min, distinct)
        if distinct < 2:
            raise Refused(f"K6 fails at {seed} {s} {p}: the {DRAWS} draws gave {distinct} distinct patched cosine array(s)")
        for dr in r["draws"]:
            if dr["k5_overlap"] or dr["k5_dup_ids"]:
                raise Refused(f"K5 fails at {seed} {s} {p}")
        for d, dr in enumerate(r["draws"]):
            pooled[(seed, s, d)][0] += dr["n_placebo_members"]
            pooled[(seed, s, d)][1] += r["n_real_members"]
    rho_min = min(a / b for a, b in pooled.values())
    for seed in SEEDS:                       # K3 as in M1z: the real patch reproduces C5 M1y's pooled medians at state 24
        for s in STEPS:
            for key, (arm, win) in WINDOWS.items():
                key_y = f"{arm}{win[0]}-{win[1]}"
                for fr in FRAMES:
                    mine = np.median(np.concatenate([np.asarray(M[(seed, s, p)]["real"][key][fr]) for p in V1]))
                    theirs = np.median(np.concatenate([np.asarray(json.loads(m1y.rec_path(M1Y, seed, s, p).read_text())["runs"][key_y][fr]["24"]) for p in V1]))
                    k3 = max(k3, abs(float(mine - theirs)))
    if k1 > 1e-5 or k2 > 0 or k3 > 1e-6 or k4 > 0 or k7 > 1e-6 or rho_min < RHO_MIN:
        raise Refused(f"known answers fail: K1 {k1:.2e} (1e-5), K2 {k2:.2e} (0), K3 {k3:.2e} (1e-6), K4 {k4:.2e} (0), K5 min rho {rho_min:.3f} (≥ {RHO_MIN}), K7 {k7:.2e} (1e-6)")
    return {"K1_baseline_cos_vs_c5m1u_worst": k1, "K2_identity_patch_max_abs": k2, "K3_real_patch_vs_c5m1y_worst": k3, "K4_placebo_members_equal_first_max_abs": k4,
            "K5_min_rho_over_draws": rho_min, "K6_min_distinct_cosine_arrays": k6_min, "K6_min_distinct_position_sets": min(r["k6_distinct_sets"] for r in M.values()), "K7_E_repeat_worst": k7}


def cell(M: dict, seed: int, step: int) -> dict:
    out = {}
    for fr in FRAMES:
        bm = float(np.median(np.concatenate([np.asarray(M[(seed, step, p)]["base"][fr]) for p in V1])))
        out[fr] = {"base_median": bm}
        for key in WINDOWS:
            real = float(np.median(np.concatenate([np.asarray(M[(seed, step, p)]["real"][key][fr]) for p in V1])))
            Rr = (real - bm) / max(1.0 - bm, 1e-12)
            draws = []
            for d in range(DRAWS):
                g = float(np.median(np.concatenate([np.asarray(M[(seed, step, p)]["draws"][d][key][fr]) for p in V1])))
                rho = sum(M[(seed, step, p)]["draws"][d]["n_placebo_members"] for p in V1) / sum(M[(seed, step, p)]["n_real_members"] for p in V1)
                draws.append({"R_placebo": (g - bm) / max(1.0 - bm, 1e-12), "rho": rho})
            out[fr][key] = {"R_real": Rr, "draws": draws,
                            "E_real": float(np.mean([M[(seed, step, p)]["real"][key]["E"] for p in V1])),
                            "E_placebo": [float(np.mean([M[(seed, step, p)]["draws"][d][key]["E"] for p in V1])) for d in range(DRAWS)]}
    return out


def draw_label(row: dict, dr: dict, scaled: bool = True) -> str:
    p, rr = abs(dr["R_placebo"]), row["R_real"]
    q = p / dr["rho"] if scaled else p
    if rr >= NEC_R and q >= LOCAL_REL * rr:
        return "not local"
    if p < LOCAL_ABS and (rr < NEC_R or q < LOCAL_REL * rr):
        return "local"
    return "in between"


def reading(cells: dict, step: str, key: str, scaled: bool = True) -> str:
    labs = {draw_label(c[fr][key], dr, scaled) for c in cells[step].values() for fr in FRAMES for dr in c[fr][key]["draws"]}
    return "not local" if labs == {"not local"} else "local" if labs == {"local"} else "draw-dependent"


def edit_statement(cells: dict, step: str, key: str) -> tuple:
    ratios = []
    for c in cells[step].values():
        r = c["cen"][key]
        ratios.append(float(np.mean(r["E_placebo"])) / r["E_real"])
    big = sum(x > EDIT_BIG for x in ratios)
    small = sum(x < EDIT_SMALL for x in ratios)
    return ("placebo edits larger" if big >= 2 else "placebo edits smaller" if small >= 2 else "matched"), ratios


def read(a) -> int:
    out = Path(a.out)
    M = load(out)
    ka = known_answers(M)
    res = {"known_answers": ka, "code": code_sha(), "cells": {}, "reading": {}, "reading_unscaled": {}, "edit": {}}
    for s in STEPS:
        res["cells"][str(s)] = {str(sd): cell(M, sd, s) for sd in SEEDS}
    for s in STEPS:
        for key in WINDOWS:
            res["reading"][f"{s}_{key}"] = reading(res["cells"], str(s), key)
            res["reading_unscaled"][f"{s}_{key}"] = reading(res["cells"], str(s), key, scaled=False)
            res["edit"][f"{s}_{key}"] = edit_statement(res["cells"], str(s), key)
    res["populated_check"] = [res["cells"]["4000"]["0"]["cen"][k]["R_real"] for k in WINDOWS]
    write_record(out / "results.json", res, require=["populated_check"])
    print(json.dumps(ka))
    for k in res["reading"]:
        print("READING", k, res["reading"][k], "| unscaled:", res["reading_unscaled"][k], "| edit:", res["edit"][k][0], [round(x, 2) for x in res["edit"][k][1]])
    for s, cs in res["cells"].items():
        for sd, c in cs.items():
            for key in WINDOWS:
                r = c["cen"][key]
                ps = [d["R_placebo"] for d in r["draws"]]
                print(f"step {s} seed {sd} cen {key}: real R {r['R_real']:.2f} placebo min {min(ps):+.3f} med {np.median(ps):+.3f} max {max(ps):+.3f}  rho {min(d['rho'] for d in r['draws']):.2f}–{max(d['rho'] for d in r['draws']):.2f}  E real {r['E_real']:.3f} placebo {np.mean(r['E_placebo']):.3f}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
