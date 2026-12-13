"""C5 M1u: how identical tokens part (`design-C5m1u.md`, frozen before any output).

    HF_HOME=… python -m trackC_writeup.c5_m1u run  --out <dir>
    python -m trackC_writeup.c5_m1u read --out <dir>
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
from trackC_writeup import c5_m1l as m1l

SEEDS = (0, 1, 4)
STEPS = (128, 512, 1000, 4000, 143000)
FRAMES = ("raw", "cen")
T = 25
PART_BAR, RHO_BAR = 0.5, 0.2
K2_TOL = {"cen": 1e-9, "raw": 1.0}     # placed (from float32 arithmetic, not calibrated on output): centred relative to the pair part; raw in units of the rounding scale (design revision note)
M1L = DATA / "trackC" / "c5m1l" / "2026-12-13"


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1u.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


def same_pairs(ids) -> tuple:
    """The set P: i < j, equal ids, i ≥ 1. Returns (i, j) index arrays and each pair's count c of its token in the prompt."""
    ids = np.asarray(ids)
    iu, ju = np.triu_indices(len(ids), 1)
    m = (ids[iu] == ids[ju]) & (iu >= 1)
    iu, ju = iu[m], ju[m]
    cnt = np.array([int((ids == ids[i]).sum()) for i in iu], int)
    return iu, ju, cnt


def one_pass(model, tok, prompt: str, device) -> dict:
    import torch
    from core.config import PROMPTS
    from core.models import layernorm_to_sphere
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    with torch.no_grad():
        o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    iu, ju, cnt = same_pairs(ids)
    clouds = {"raw": [], "cen": []}
    for hs in o.hidden_states:
        U32 = layernorm_to_sphere(hs[0].to(torch.float32).cpu()).numpy()
        clouds["raw"].append(U32)
        clouds["cen"].append(c2_aniso.centred(U32))
    rec = {"prompt": prompt, "n": len(ids), "ids": ids, "i": iu.tolist(), "j": ju.tolist(), "count": cnt.tolist()}
    for fr in FRAMES:
        rec["G_" + fr] = np.stack([(U[iu] * U[ju]).sum(1).astype(np.float64) for U in clouds[fr]]).tolist()   # (T, pairs)
        # the cloud's own transition totals of the k >= 3 part, for K2 (M1l's decomposition, same function)
        Gs = [(U @ U.T).astype(np.float64) for U in clouds[fr]]
        tot = []
        for t in range(1, len(Gs)):
            c = (m1l.h(Gs[t]) - m1l.h(Gs[t - 1])) / len(ids) ** 2
            tot.append(float(c.sum()))
        rec["total_" + fr] = tot
    return rec


def check_populated(rec: dict) -> None:
    for fr in FRAMES:
        G = np.asarray(rec["G_" + fr], float)
        if G.ndim != 2 or G.shape[0] != T or G.shape[1] != len(rec["i"]) or not np.all(np.isfinite(G)) or np.abs(G).max() > 1 + 1e-6:
            raise Refused(f"{rec.get('seed')} {rec.get('step')} {rec.get('prompt')}: G_{fr} {G.shape}")
    if len(rec["i"]) == 0:
        raise Refused(f"{rec.get('prompt')}: no same-id pairs")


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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1u.md", "code": code_sha(), "seeds": list(SEEDS), "steps": list(STEPS),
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
                rec = one_pass(model, tok, p, device)
                rec.update(seed=seed, step=step, code=code_sha())
                check_populated(rec)
                write_record(rec_path(out, seed, step, p), rec, require=["G_cen"], indent=None)
                if first:
                    G = np.asarray(rec["G_raw"])
                    print(f"first record populated: seed {seed} step {step} {p} n {rec['n']} pairs {G.shape[1]} raw median G state 0 {np.median(G[0]):.4f}, 12 {np.median(G[12]):.3f}, 24 {np.median(G[24]):.3f}", flush=True)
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
    k1_worst, k1_count, k2_worst, k2_n = 0.0, 0, {"raw": 0.0, "cen": 0.0}, 0
    for (seed, s, p), r in M.items():
        ids = np.asarray(r["ids"])
        _, c = np.unique(ids, return_counts=True)
        want = int((c * (c - 1) // 2).sum()) - int(sum(1 for j in range(1, len(ids)) if ids[j] == ids[0]))
        k1_count = max(k1_count, abs(want - len(r["i"])))
        k1_worst = max(k1_worst, float(np.abs(1.0 - np.asarray(r["G_raw"])[0]).max()))
        if s in (512, 1000) and not (M1L / f"seed{seed}" / "records" / f"step{s}_{p}.json").exists():
            raise Refused(f"K2 reference missing: {M1L / f'seed{seed}' / 'records' / f'step{s}_{p}.json'}")
        if s in (512, 1000):
            ref = json.loads((M1L / f"seed{seed}" / "records" / f"step{s}_{p}.json").read_text())
            n = r["n"]
            for fr in FRAMES:
                G = np.asarray(r["G_" + fr])
                hh = lambda g: m1l.h(g)
                for t in range(1, T):
                    st = ref["cloud_" + fr][t - 1]
                    if st["thin"]:
                        continue
                    pair_part = 2.0 * float((hh(G[t]) - hh(G[t - 1])).sum()) / n ** 2
                    tot = r["total_" + fr][t - 1]
                    d = abs(pair_part - st["same"] * tot)
                    if fr == "raw":      # float32 pair cosines against a float32 matmul: the diff in units of the rounding scale (design revision note)
                        hp = lambda g: (np.exp(m1l.BETA * g) - 1 - m1l.BETA * g) / 2
                        d /= 2 * 6e-8 * 2 * float((np.abs(hp(G[t])) + np.abs(hp(G[t - 1]))).sum()) / n ** 2
                    else:
                        d /= max(abs(pair_part), 1e-12)
                    k2_worst[fr] = max(k2_worst[fr], d)
                    k2_n += 1
    if k1_worst > 1e-5 or k1_count > 0 or k2_worst["cen"] > K2_TOL["cen"] or k2_worst["raw"] > K2_TOL["raw"]:
        raise Refused(f"known answers fail: K1 state-0 {k1_worst:.2e}, pair-count diff {k1_count}; K2 {k2_worst} over {k2_n} transitions")
    return {"K1_state0_worst": k1_worst, "K1_pair_count_diff": k1_count, "K2_pair_part_vs_c5m1l_worst (cen: relative; raw: in float32 rounding units)": k2_worst, "K2_transitions": k2_n}


def spearman(x, y) -> float:
    from scipy.stats import spearmanr
    if len(x) < 5 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y)[0])


def rho_label(rho: float) -> str:
    if not np.isfinite(rho):
        return "not read"
    return "farther / more frequent pairs part more" if rho < -RHO_BAR else ("part less" if rho > RHO_BAR else "no clear dependence")


def cell(M: dict, seed: int, step: int, fr: str) -> dict:
    G = np.concatenate([np.asarray(M[(seed, step, p)]["G_" + fr]) for p in V1], axis=1)             # (T, pairs)
    gap = np.concatenate([np.asarray(M[(seed, step, p)]["j"]) - np.asarray(M[(seed, step, p)]["i"]) for p in V1])
    cnt = np.concatenate([np.asarray(M[(seed, step, p)]["count"]) for p in V1])
    med = np.median(G, axis=1)
    below = np.where(med < PART_BAR)[0]
    q1, q2 = np.quantile(gap, [1 / 3, 2 / 3])
    terc = [gap <= q1, (gap > q1) & (gap <= q2), gap > q2]
    fin = G[-1]
    rg, rc = spearman(np.log(gap), fin), spearman(np.log(cnt), fin)
    return {"pairs": int(G.shape[1]), "curve_median": [float(x) for x in med], "parting_state": (int(below[0]) if len(below) else None),
            "final_median": float(med[-1]),
            "U2": {"rho": rg, "label": rho_label(rg), "terciles_final_median": [float(np.median(fin[m])) if m.any() else None for m in terc]},
            "U3": {"rho": rc, "label": rho_label(rc), "final_median_c2": float(np.median(fin[cnt == 2])) if (cnt == 2).any() else None,
                   "final_median_c5plus": float(np.median(fin[cnt >= 5])) if (cnt >= 5).any() else None}}


def sentence(labels: list) -> str:
    if all(l == "not read" for l in labels):
        return "not read"
    for lab in dict.fromkeys(labels):
        if lab != "not read" and sum(x == lab for x in labels) >= 2:
            return lab
    return "mixed"


def read(a) -> int:
    out = Path(a.out)
    M = load(out)
    ka = known_answers(M)
    res = {"known_answers": ka, "code": code_sha(), "cells": {}, "sentences": {}}
    for fr in FRAMES:
        for s in STEPS:
            cs = {str(sd): cell(M, sd, s, fr) for sd in SEEDS}
            res["cells"].setdefault(fr, {})[str(s)] = cs
            res["sentences"][f"{fr}_step{s}"] = {"U2": sentence([c["U2"]["label"] for c in cs.values()]), "U3": sentence([c["U3"]["label"] for c in cs.values()]),
                                                 "parting_state": [c["parting_state"] for c in cs.values()]}
    res["populated_check"] = res["cells"]["cen"]["512"]["0"]["curve_median"]
    write_record(out / "results.json", res, require=["populated_check"])   # None = "does not part" (no state below the bar)
    print(json.dumps(ka))
    for k, v in res["sentences"].items():
        print("SENT", k, json.dumps(v))
    for fr, bys in res["cells"].items():
        for s, cs in bys.items():
            for sd, c in cs.items():
                cv = c["curve_median"]
                print(fr, s, sd, "pairs", c["pairs"], "curve@0,6,12,18,24", [round(cv[t], 3) for t in (0, 6, 12, 18, 24)], "parts@", c["parting_state"],
                      "gap rho", round(c["U2"]["rho"], 3), "terc", [None if x is None else round(x, 3) for x in c["U2"]["terciles_final_median"]],
                      "cnt rho", round(c["U3"]["rho"], 3), "c2/c5+", c["U3"]["final_median_c2"] and round(c["U3"]["final_median_c2"], 3), c["U3"]["final_median_c5plus"] and round(c["U3"]["final_median_c5plus"], 3))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS), help="run only: which seeds to pass (read reads all of SEEDS)")
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
