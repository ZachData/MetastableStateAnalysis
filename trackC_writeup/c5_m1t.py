"""C5 M1t: C5 M1l's pair split on pythia-70m (seeds 0, 1, 4) and pythia-160m (seed 0), raw and centred (`design-C5m1t.md`, frozen before any output).

    HF_HOME=… python -m trackC_writeup.c5_m1t run  --out <dir>
    python -m trackC_writeup.c5_m1t read --out <dir>      # known answers K1–K5, then the labels; refuses unless they hold
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict

import numpy as np

from core.records import write_record
from trackA_force.a1a import DATA, REPO, V1
from trackA_force.a5_seeds import MAX_TOKENS, REL_TOL, TOKENIZER
from trackC_writeup import c2_aniso
from trackC_writeup import c5_m1l as m1l
from trackC_writeup import c5_m1n as m1n
from trackC_writeup import c5_m1s as m1s
from trackC_writeup.c5_m1_moments import K, terms
from trackC_writeup.c5_m1x import moments

MODELS = {"pythia-160m": m1s.MODELS["pythia-160m"], "pythia-70m": m1s.MODELS["pythia-70m"]}
SEEDS = {"pythia-160m": (0,), "pythia-70m": (0, 1, 4)}
STEPS = (256, 512, 1000, 2000)
FRAMES = ("raw", "cen")
BETA, R_NULL, THIN = m1l.BETA, m1l.R_NULL, m1l.THIN
M1S = DATA / "trackC" / "c5m1s" / "2026-12-13"


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1t.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, model: str, seed: int, step: int, prompt: str) -> Path:
    return out / model / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


def check_populated(rec: dict, T: int) -> None:
    for fr in FRAMES:
        m = np.asarray(rec["m_" + fr], float)
        if m.shape != (T, K) or not np.all(np.isfinite(m)):
            raise Refused(f"{rec.get('model')} {rec.get('seed')} {rec.get('step')} {rec.get('prompt')}: m_{fr} {m.shape}")
        for key in ("cloud_", "null_"):
            st = rec[key + fr]
            if len(st) != T - 1:
                raise Refused(f"{key}{fr}: {len(st)} transitions, expected {T - 1}")
            for s in st:
                for k, v in s.items():
                    if k != "thin" and not np.isfinite(v):
                        raise Refused(f"{key}{fr}: non-finite {k}")


def one_pass(model, tok, prompt: str, device, seed: int) -> dict:
    """C5 M1l's `one_pass`, any number of states."""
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
        rec["cloud_" + fr] = m1l.series_stats(Gs, ids)
        g = torch.Generator(device="cuda").manual_seed(seed)
        Us = m1n._tensors(clouds[fr], "cuda")
        mu = [U.mean(0, keepdim=True) for U in Us]
        draws = []
        for _ in range(R_NULL):
            Xs = m1n._draw(Us, mu, torch.randn(len(ids), len(ids), generator=g, device="cuda", dtype=torch.float32))
            draws.append(m1l.series_stats([(X @ X.T).double().cpu().numpy() for X in Xs], ids))
        rec["null_" + fr] = m1l._average(draws)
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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1t.md", "code": code_sha(), "K": K, "seeds": {k: list(v) for k, v in SEEDS.items()},
                 "steps": list(STEPS), "prompts": list(V1), "frames": list(FRAMES), "beta": BETA, "R_null": R_NULL, "dtype": "float32", "tf32": False,
                 "hf_home": os.environ.get("HF_HOME", "")}, require=["steps"])
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    t0, first = time.time(), True
    for name in a.models:
        cfg = MODELS[name]
        for seed in SEEDS[name]:
            (out / name / f"seed{seed}" / "records").mkdir(parents=True, exist_ok=True)
            for step in STEPS:
                todo = [p for p in V1 if not rec_path(out, name, seed, step, p).exists()]
                if not todo:
                    continue
                model = from_pretrained_eager(GPTNeoXForCausalLM, cfg["repo"](seed), revision=f"step{step}",
                                              torch_dtype=torch.float32).to(device).eval()
                for p in todo:
                    rec = one_pass(model, tok, p, device, seed=seed * 100003 + step)
                    rec.update(model=name, seed=seed, step=step, code=code_sha())
                    check_populated(rec, cfg["T"])
                    write_record(rec_path(out, name, seed, step, p), rec, require=["m_cen"], indent=None)
                    if first:
                        c = [s for s in rec["cloud_raw"] if not s["thin"]][-1]
                        print(f"first record populated: {name} seed {seed} step {step} {p} n {rec['n']} raw last transition: top5 {c['top5']:.3f} "
                              f"first {c['first']:.3f} same {c['same']:.3f} tight {c['tight']:.3f}", flush=True)
                        first = False
                del model
                torch.cuda.empty_cache()
            print(f"{name} seed {seed} done ({time.time() - t0:.0f} s)", flush=True)
    return 0


def load(out: Path, name: str) -> Dict[tuple, dict]:
    M = {}
    for seed in SEEDS[name]:
        for s in STEPS:
            for p in V1:
                f = rec_path(out, name, seed, s, p)
                if not f.exists():
                    raise Refused(f"{f}: missing")
                r = json.loads(f.read_text())
                check_populated(r, MODELS[name]["T"])
                M[(seed, s, p)] = r
    return M


def known_answers(M: dict, name: str) -> dict:
    worst, cls, vs_s = 0.0, 0.0, 0.0
    for (seed, s, p), r in M.items():
        ref = json.loads(m1s.rec_path(M1S, name, seed, s, p).read_text())
        for fr in FRAMES:
            m = np.array(r["m_" + fr])
            refm = np.array(ref["m"]["full"]["raw" if fr == "raw" else "cen"])
            vs_s = max(vs_s, float(np.max(np.abs(m - refm) / np.maximum(np.abs(refm), 1e-300))))
            t = terms(m, BETA)
            dE = np.diff(t.sum(-1))
            d3 = dE - np.diff(t[:, 1]) - np.diff(t[:, 2])
            for i, st in enumerate(r["cloud_" + fr]):
                worst = max(worst, abs(st["total"] - d3[i]) / (abs(dE[i]) + 1e-12))
                if not st["thin"]:
                    cls = max(cls, abs(st["first"] + st["same"] + st["tight"] + st["rest"] - 1))
    if worst > 1e-6 or cls > 1e-9 or vs_s > 1e-9:
        raise Refused(f"known answers fail ({name}): K1 {worst:.2e} (tol 1e-6), K2 {cls:.2e}, K4 moments vs C5 M1s {vs_s:.2e}")
    return {"K1_total_vs_moments_worst_rel": worst, "K2_class_sum_worst": cls, "K4_moments_vs_c5m1s_worst_rel": vs_s}


def sentence_of(labels: list) -> str:
    return "not read" if all(l == "not read" for l in labels) else m1l.sentence(labels)


def cell_of(M: dict, seed: int, fr: str) -> dict:
    prs, cs, ns = [], [], []
    for s in STEPS:
        for p in V1:
            r = M[(seed, s, p)]
            e = terms(np.array(r["m_" + fr]), BETA).sum(-1)
            for i in range(1, len(e)):
                if (e[i - 1] - e[i]) / abs(e[i - 1]) > REL_TOL:
                    c, nl = r["cloud_" + fr][i - 1], r["null_" + fr][i - 1]
                    if not c["thin"] and not nl["thin"]:
                        prs.append((c, nl)); cs.append(c); ns.append(nl)
    cell = {"drops_paired": len(prs), "thin": len(prs) < THIN}
    if not cell["thin"]:
        cell["cloud"], cell["null"], cell["excess"] = m1l.medians(cs), m1l.medians(ns), m1l.paired_excess(prs)
        cell["label"] = m1l.label(cell["excess"], cell["cloud"], cell["null"])
    return cell


def read(a) -> int:
    out = Path(a.out)
    pl = m1l.planted_checks()
    res = {"planted": pl["checks"], "code": code_sha(), "models": {}}
    for name in a.models:
        M = load(out, name)
        ka = known_answers(M, name)
        cells = {fr: {str(sd): cell_of(M, sd, fr) for sd in SEEDS[name]} for fr in FRAMES}
        labels = {fr: {sd: c.get("label", "not read") for sd, c in cells[fr].items()} for fr in FRAMES}
        res["models"][name] = {"known_answers": ka, "cells": cells, "labels": labels,
                               "sentence": {fr: (sentence_of(list(labels[fr].values())) if len(labels[fr]) >= 3 else None) for fr in FRAMES}}
    res["populated_check"] = {n: r["cells"]["cen"]["0"]["drops_paired"] for n, r in res["models"].items()}
    write_record(out / "results.json", res, require=["populated_check"],
                 allow_constant={"populated_check": "the drop counts of two models can be equal (zero-drop cells read 'not read'); finiteness and presence are still checked"})
    print(json.dumps(res["planted"]))
    for name, r in res["models"].items():
        print("==", name, json.dumps(r["known_answers"]))
        for fr in FRAMES:
            print("SENTENCE", name, fr, r["sentence"][fr], json.dumps(r["labels"][fr]))
            for sd, c in r["cells"][fr].items():
                if c["thin"]:
                    print("   seed", sd, "thin", c["drops_paired"])
                else:
                    print("   seed", sd, c["drops_paired"], "cloud", {k: round(x, 3) for k, x in c["cloud"].items()},
                          "EXCESS", {k: round(x, 3) for k, x in c["excess"].items()}, c["label"])
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
