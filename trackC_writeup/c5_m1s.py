"""C5 M1s: the C5 chain on smaller rungs, pythia-160m (seed 0) and pythia-70m (seeds 0–9) (`design-C5m1s.md`, frozen before any output).

S1: the energy-violation dates by arm (full / dedup / sub), C5 M1d's rule; S2/S3: C5 M1n's E_D of the full cloud and of the cloud with the
same-id pairs masked (C5 M1r), cells pooled over the steps 256 / 512 / 1000 / 2000.

    HF_HOME=… python -m trackC_writeup.c5_m1s run  --out <dir> [--models pythia-160m pythia-70m]    # GPU pass
    python -m trackC_writeup.c5_m1s read --out <dir>      # known answers, S1–S3; refuses unless they hold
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
from trackA_force import a3
from trackA_force.a1a import REPO, STEPS, V1
from trackA_force.a5_seeds import MAX_TOKENS, TOKENIZER

K1_TOL = 1e-9          # placed: the design's frozen K1 bar (design-C5m1s.md, K1); CodeRabbit round 4: the code had used ENERGY_TOL = 1e-4
from trackC_writeup import c2_aniso
from trackC_writeup import c5_m1d as m1d
from trackC_writeup import c5_m1n as m1n
from trackC_writeup import c5_m1r as m1r
from trackC_writeup.c5_m1_moments import K, energy, n_viol

MODELS = {
    "pythia-160m": {"seeds": (0,), "T": 13, "repo": lambda s: "EleutherAI/pythia-160m"},
    "pythia-70m": {"seeds": tuple(range(10)), "T": 7,
                   "repo": lambda s: "EleutherAI/pythia-70m" if s == 0 else f"EleutherAI/pythia-70m-seed{s}"},
}
Q_SEEDS = {"pythia-160m": (0,), "pythia-70m": (0, 1, 4)}
S_Q = (256, 512, 1000, 2000)
FRAMES = ("raw", "cen")
BETAS = (1.0, 3.5)
BETA_Q = 3.5
ARMS = m1d.ARMS
NOISE_BAR = m1r.ALL_OF_IT


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1s.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, model: str, seed: int, step: int, prompt: str) -> Path:
    return out / model / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


# ---------------------------------------------------------------- the pass

def check_populated(rec: dict, T: int) -> None:
    for arm in ARMS:
        for fr in FRAMES:
            m = np.asarray(rec["m"][arm][fr], float)
            if m.shape != (T, K) or not np.all(np.isfinite(m)):
                raise Refused(f"{rec.get('model')} {rec.get('seed')} {rec.get('step')} {rec.get('prompt')}: m {arm} {fr} {m.shape}")
    for fr in FRAMES:
        if np.asarray(rec["m_masked"][fr], float).shape != (T, K):
            raise Refused(f"{rec.get('prompt')}: m_masked {fr}")
    rows = rec["rows"]
    if len(rows["dedup"]) < 2 or rows["dedup"][0] != 0 or any(len(rows[f"sub{i}"]) != len(rows["dedup"]) for i in range(m1d.N_SUB)):
        raise Refused(f"{rec.get('prompt')}: arm rows")
    if rec["n_masked_pairs"] != m1r.n_masked(rec["ids"]):
        raise Refused(f"{rec.get('prompt')}: mask pair count")
    if "null" in rec:
        for fr in FRAMES:
            for kind in ("full", "masked"):
                a = np.asarray(rec["null"][fr][kind]["mn"], float)
                if a.shape != (T, K) or not np.all(np.isfinite(a)):
                    raise Refused(f"{rec.get('prompt')}: null {fr} {kind}")


def one_pass(model, tok, prompt: str, device, seed: int, step: int, name: str) -> dict:
    import torch
    from core.config import PROMPTS
    from core.models import layernorm_to_sphere
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    with torch.no_grad():
        o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    U32s = [layernorm_to_sphere(h[0].to(torch.float32).cpu()).numpy() for h in o.hidden_states]
    rows = m1d.arm_rows(prompt, ids)
    mask = m1r.same_id_mask(ids)
    rec = {"prompt": prompt, "n": len(ids), "n_unique": int(len(rows["dedup"])), "ids": ids, "ids_sha": hashlib.sha256(str(ids).encode()).hexdigest()[:12],
           "rows": {a: r.tolist() for a, r in rows.items() if a != "full"}, "n_masked_pairs": m1r.n_masked(ids),
           "m": {a: {} for a in ARMS}, "m_masked": {}, "e1_lib": [c2_aniso.energy(U) for U in U32s]}
    full = {}
    for arm in ARMS:
        for fr in FRAMES:
            cl = m1d.frame_clouds(U32s, rows[arm], fr)
            rec["m"][arm][fr] = m1d.series_moments(cl, fr)
            if arm == "full":
                full[fr] = cl
    for fr in FRAMES:
        rec["m_masked"][fr] = [m1r.moments_masked((U @ U.T).astype(np.float64), mask) for U in full[fr]]
    if seed in Q_SEEDS[name] and step in S_Q:
        rec["null"] = {}
        for fr in FRAMES:
            nf = m1n.null_and_surrogate(full[fr], seed=seed * 100003 + step, device="cuda", betas=(BETA_Q,))
            nm = m1r.null_and_surrogate_masked(full[fr], mask, seed=seed * 100003 + step, device="cuda", betas=(BETA_Q,))
            rec["null"][fr] = {k: {"mn": v["mn"].tolist(), "sd": v["sd"].tolist(), "surr": v["surr"]} for k, v in (("full", nf), ("masked", nm))}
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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1s.md", "code": code_sha(), "K": K, "models": list(a.models),
                 "steps": list(STEPS), "prompts": list(V1), "frames": list(FRAMES), "arms": list(ARMS), "q_seeds": {k: list(v) for k, v in Q_SEEDS.items()},
                 "q_steps": list(S_Q), "beta_q": BETA_Q, "dtype": "float32", "tf32": False, "hf_home": os.environ.get("HF_HOME", "")}, require=["steps"])
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    t0, first = time.time(), True
    for name in a.models:
        cfg = MODELS[name]
        for seed in cfg["seeds"]:
            (out / name / f"seed{seed}" / "records").mkdir(parents=True, exist_ok=True)
            for step in STEPS:
                todo = [p for p in V1 if not rec_path(out, name, seed, step, p).exists()]
                if not todo:
                    continue
                model = from_pretrained_eager(GPTNeoXForCausalLM, cfg["repo"](seed), revision=f"step{step}",
                                              torch_dtype=torch.float32).to(device).eval()
                if next(model.parameters()).dtype != torch.float32:
                    raise Refused(f"{name} seed {seed} step {step}: weights are not float32")
                for p in todo:
                    rec = one_pass(model, tok, p, device, seed, step, name)
                    rec.update(model=name, seed=seed, step=step, code=code_sha())
                    check_populated(rec, cfg["T"])
                    write_record(rec_path(out, name, seed, step, p), rec, require=["m"], indent=None)
                    if first:
                        print(f"first record populated: {name} seed {seed} step {step} {p} n {rec['n']} n_unique {rec['n_unique']} masked pairs {rec['n_masked_pairs']} "
                              f"E1 raw full [-1] {energy(np.array(rec['m']['full']['raw']), 1.0)[-1]:.6f} lib {rec['e1_lib'][-1]:.6f}", flush=True)
                        first = False
                del model
                torch.cuda.empty_cache()
            print(f"{name} seed {seed} done ({time.time() - t0:.0f} s)", flush=True)
    return 0


# ---------------------------------------------------------------- the reading

def load(out: Path, name: str) -> Dict[tuple, dict]:
    cfg, M = MODELS[name], {}
    for seed in cfg["seeds"]:
        for s in STEPS:
            for p in V1:
                f = rec_path(out, name, seed, s, p)
                if not f.exists():
                    raise Refused(f"{f}: missing")
                r = json.loads(f.read_text())
                check_populated(r, cfg["T"])
                M[(seed, s, p)] = r
    return M


def known_answers(M: dict) -> dict:
    """K1: the moments' E_1 equals the library's energy on the same raw cloud; K2/K4 are `check_populated`."""
    worst = 0.0
    for r in M.values():
        e = energy(np.array(r["m"]["full"]["raw"]), 1.0)
        worst = max(worst, float(np.max(np.abs(e - np.array(r["e1_lib"])) / np.abs(np.array(r["e1_lib"])))))
    if worst > K1_TOL:
        raise Refused(f"K1 fails: E_1 from the moments differs from the library's by {worst:.2e} relative (tol {K1_TOL})")
    return {"K1_E1_moments_vs_library_worst_rel": worst, "tol": K1_TOL,
            "unique_fraction_min_max": [min(r["n_unique"] / r["n"] for r in M.values()), max(r["n_unique"] / r["n"] for r in M.values())]}


def v_series(M: dict, seeds, seed, arm, fr, beta) -> np.ndarray:
    return np.array([sum(n_viol(energy(np.array(M[(seed, s, p)]["m"][arm][fr]), beta)) for p in V1) for s in STEPS], float)


def s1(M: dict, name: str) -> dict:
    seeds = MODELS[name]["seeds"]
    out = {}
    for fr in FRAMES:
        for b in BETAS:
            V = {"full": {s: v_series(M, seeds, s, "full", fr, b) for s in seeds},
                 "dedup": {s: v_series(M, seeds, s, "dedup", fr, b) for s in seeds},
                 "sub": {s: np.mean([v_series(M, seeds, s, f"sub{i}", fr, b) for i in range(m1d.N_SUB)], axis=0) for s in seeds}}
            dates = {arm: [m1d.date_of(V[arm][s]) for s in seeds] for arm in V}
            cell = {"V_full_median": [float(np.median([V["full"][s][i] for s in seeds])) for i in range(len(STEPS))],
                    "V_dedup_median": [float(np.median([V["dedup"][s][i] for s in seeds])) for i in range(len(STEPS))],
                    "dates": {arm: [d["step"] for d in dates[arm]] for arm in dates}}
            if len(seeds) >= 8:
                cell["dedup"] = m1d.survival(dates["full"], dates["dedup"])
                cell["sub"] = m1d.survival(dates["full"], dates["sub"])
            out[f"{fr}_beta{b}"] = cell
    return out


def pooled_cell(M: dict, seed: int, fr: str, kind: str) -> dict:
    real, surr = [], []
    for s in S_Q:
        for p in V1:
            r = M[(seed, s, p)]
            m = np.array(r["m"]["full"][fr] if kind == "full" else r["m_masked"][fr])
            n = r["null"][fr][kind]
            real += m1n.drop_stats(m, np.array(n["mn"]), BETA_Q)
            surr += n["surr"][str(BETA_Q)]
    return m1n.excess(m1n.cell_of(real), m1n.cell_of(surr))


def s3_label(full: dict, masked: dict) -> str:
    if full.get("thin") or masked.get("thin"):
        return "not read"
    if m1n.label(full) != "beyond second order":
        return "no excess to remove"
    return "same-id pairs are all of it" if masked["E_D"] < NOISE_BAR else "a residual in other pairs"


def sentence_of(labels: list) -> str:
    """M1n's sentence (the label shared by >= 2 read seeds, else "mixed"), except that cells all "not read" give "not read"
    (M1n's function returns "mixed" for them; found by `/challenge-pr` round 3, left in M1n because its records quote it)."""
    if all(l == "not read" for l in labels):
        return "not read"
    return m1n.sentence(labels)


def s2(M: dict, name: str) -> dict:
    out = {}
    for fr in FRAMES:
        cells, labs = {}, {}
        for seed in Q_SEEDS[name]:
            f, m = pooled_cell(M, seed, fr, "full"), pooled_cell(M, seed, fr, "masked")
            cells[str(seed)] = {"full": f, "masked": m, "full_label": None if f.get("thin") else m1n.label(f), "masked_label": None if m.get("thin") else m1n.label(m)}
            labs[str(seed)] = s3_label(f, m)
        out[fr] = {"cells": cells, "labels": labs, "sentence": (sentence_of(list(labs.values())) if len(labs) >= 3 else None)}
    return out


def read(a) -> int:
    out = Path(a.out)
    pl = {"m1d": m1d.planted_checks(), "m1r": m1r.planted_checks()}
    res = {"planted": {k: v["checks"] for k, v in pl.items()}, "code": code_sha(), "models": {}}
    for name in a.models:
        M = load(out, name)
        ka = known_answers(M)
        res["models"][name] = {"known_answers": ka, "S1": s1(M, name), "S2_S3": s2(M, name)}
    res["populated_check"] = {n: r["S1"]["raw_beta1.0"]["V_full_median"] for n, r in res["models"].items()}
    write_record(out / "results.json", res, require=["populated_check"])   # None = a cell that is thin or a sentence not asked (160m has one seed)
    print(json.dumps(res["planted"]))
    for name, r in res["models"].items():
        print("==", name, json.dumps(r["known_answers"]))
        for key, c in r["S1"].items():
            print("S1", name, key, "dates full", c["dates"]["full"], "dedup", c["dates"]["dedup"], "sub", c["dates"]["sub"],
                  "| dedup", json.dumps(c.get("dedup")), "sub", json.dumps(c.get("sub")))
        for fr, c in r["S2_S3"].items():
            print("S3", name, fr, "sentence", c["sentence"], json.dumps(c["labels"]))
            for sd, cc in c["cells"].items():
                f, m = cc["full"], cc["masked"]
                print("    seed", sd, "full", "thin %d" % f["drops_real"] if f["thin"] else (round(f["E_D"], 3), f["drops_real"], cc["full_label"]),
                      "masked", "thin %d" % m["drops_real"] if m["thin"] else (round(m["E_D"], 3), m["drops_real"], cc["masked_label"]))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
