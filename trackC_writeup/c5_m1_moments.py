"""C5 M1: E_β's moment profile on pythia-410m seed 0 (`design-C5m1.md`, frozen before any output).

E_β = ½ Σ_k β^(k−1) m_k / k!, m_0 = 1, m_k = mean over all n² pairs of ⟨x_i,x_j⟩^k.

    python -m trackC_writeup.c5_m1_moments run  --out <dir>     # GPU pass, one record per (step, prompt)
    python -m trackC_writeup.c5_m1_moments read --out <dir>     # Q1–Q3, refuses unless the known answer holds
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Sequence

import numpy as np

from core.records import write_record
from trackA_force import a3
from trackA_force.a1a import DATA, REPO, STEPS, V1
from trackA_force.a5_seeds import MAX_TOKENS, REL_TOL, TOKENIZER, ENERGY_TOL

K = 24
BETAS = (1.0, 2.0, 3.5, 5.0)
A5_RECS = DATA / "trackA" / "a5" / "2026-10-20-u1" / "seed0" / "records"
DROP_STEPS = (128, 256, 512, 1000)
PROFILE_STEPS = (0, 128, 512, 1000, 143000)
PROFILE_STATES = (0, 12, 24)


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1_moments.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, step: int, prompt: str) -> Path:
    return out / "records" / f"step{step}_{prompt}.json"


# ---------------------------------------------------------------- pure

def terms(m: np.ndarray, beta: float) -> np.ndarray:
    """(..., K+1) the terms t_k = ½ β^(k−1) m_k / k! of E_β, k = 0…K; m is (..., K) for k = 1…K."""
    m = np.asarray(m, float)
    k = np.arange(0, K + 1)
    m0 = np.concatenate([np.ones(m.shape[:-1] + (1,)), m], axis=-1)
    fact = np.array([math.factorial(i) for i in k], float)
    return 0.5 * beta ** (k - 1.0) * m0 / fact


def energy(m: np.ndarray, beta: float) -> np.ndarray:
    return terms(m, beta).sum(-1)


def n_viol(e: Sequence[float]) -> int:
    from core.metrics import energy_violation_severity
    return energy_violation_severity(list(e), rel_tol=REL_TOL)["n_violations"]


def drop_split(m: np.ndarray, beta: float) -> list:
    """Per transition t = 1…24 of one series (25, K): the drops (rel. fall > 1e-3) and ΔE split by k."""
    t = terms(m, beta)
    e = t.sum(-1)
    out = []
    for i in range(1, e.shape[0]):
        d = e[i] - e[i - 1]
        if (e[i - 1] - e[i]) / abs(e[i - 1]) <= REL_TOL:
            continue
        dk1, dk2 = t[i, 1] - t[i - 1, 1], t[i, 2] - t[i - 1, 2]
        out.append({"t": i, "dE": d, "d1": dk1, "d2": dk2, "d3p": d - dk1 - dk2,
                    "s1": dk1 / d, "s2": dk2 / d, "s3p": (d - dk1 - dk2) / d})
    return out


# ---------------------------------------------------------------- the pass

def one_pass(model, tok, prompt: str, device) -> dict:
    import torch
    from core.config import PROMPTS
    from core.models import layernorm_to_sphere
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    with torch.no_grad():
        o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    ms = []
    for h in o.hidden_states:
        U = layernorm_to_sphere(h[0].to(torch.float32).cpu()).numpy()
        G = (U @ U.T).astype(np.float64)
        ms.append([float(np.mean(G ** k)) for k in range(1, K + 1)])
    return {"prompt": prompt, "n": len(ids), "ids_sha": hashlib.sha256(str(ids).encode()).hexdigest()[:12],
            "m": ms}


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
    (out / "records").mkdir(parents=True, exist_ok=True)
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1.md", "code": code_sha(),
                 "K": K, "steps": list(STEPS), "prompts": list(V1), "dtype": "float32", "tf32": False},
                 require=["steps"])
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    t0, first = time.time(), True
    for step in STEPS:
        todo = [p for p in V1 if not rec_path(out, step, p).exists()]
        if not todo:
            continue
        model = from_pretrained_eager(GPTNeoXForCausalLM, "EleutherAI/pythia-410m", revision=f"step{step}",
                                      torch_dtype=torch.float32).to(device).eval()
        for p in todo:
            rec = one_pass(model, tok, p, device)
            rec.update(step=step, code=code_sha())
            m = np.array(rec["m"])
            if m.shape != (25, K) or not np.all(np.isfinite(m)) or abs(m[0, 0]) > 1.0001:
                raise Refused(f"unpopulated record {step} {p}: {m.shape}")
            write_record(rec_path(out, step, p), rec, require=["m"], indent=None)
            if first:
                print(f"first record populated: step {step} {p} n {rec['n']} E1[0] "
                      f"{energy(m, 1.0)[0]:.6f} E1[-1] {energy(m, 1.0)[-1]:.6f}", flush=True)
                first = False
        del model
        torch.cuda.empty_cache()
        print(f"step {step} done ({time.time() - t0:.0f} s)", flush=True)
    return 0


# ---------------------------------------------------------------- the reading

def load(out: Path) -> Dict[tuple, np.ndarray]:
    return {(s, p): np.array(json.loads(rec_path(out, s, p).read_text())["m"]) for s in STEPS for p in V1}


def known_answer(M: Dict[tuple, np.ndarray]) -> dict:
    worst, v_a5, v_ours = 0.0, [], []
    for s in STEPS:
        va = vo = 0
        for p in V1:
            ref = json.loads((A5_RECS / f"step{s}_{p}.json").read_text())["e1"]
            e = energy(M[(s, p)], 1.0)
            worst = max(worst, float(np.max(np.abs(e - np.array(ref)) / np.array(ref))))
            va += n_viol(ref)
            vo += n_viol(e)
        v_a5.append(va), v_ours.append(vo)
    if worst > ENERGY_TOL or v_a5 != v_ours:
        raise Refused(f"known answer fails: worst rel. diff {worst:.2e} (tol {ENERGY_TOL}); V A5 {v_a5} ours {v_ours}")
    trunc = max(float(terms(M[k], 5.0)[..., -1].max()) / float(energy(M[k], 5.0).min()) for k in M)
    return {"worst_rel_e1_diff": worst, "V_beta1": v_ours, "k24_term_over_E_beta5_max": trunc}


def read(a) -> int:
    out = Path(a.out)
    M = load(out)
    ka = known_answer(M)
    res = {"known_answer": ka, "code": code_sha(), "Q1": {}, "Q2": {}, "Q3": {}}
    for b in BETAS:
        v = np.array([sum(n_viol(energy(M[(s, p)], b)) for p in V1) for s in STEPS], float)
        res["Q1"][str(b)] = {"V": v.tolist(), "d4a": a3.d4a(v)}
    for b in (1.0, 3.5):
        rows = {}
        for s in DROP_STEPS:
            drops = [d for p in V1 for d in drop_split(M[(s, p)], b)]
            n = len(drops)
            rows[str(s)] = {"drops": n} if n == 0 else {
                "drops": n,
                "term_falls": {k: float(np.mean([d[f"d{k}"] < 0 for d in drops])) for k in ("1", "2", "3p")},
                "median_share": {k: float(np.median([d[f"s{k}"] for d in drops])) for k in ("1", "2", "3p")},
                "k1_over_half": float(np.mean([d["s1"] > 0.5 for d in drops]))}
        res["Q2"][str(b)] = rows
    for b in (1.0, 3.5):
        kbar = {}
        for s in PROFILE_STEPS:
            t = np.mean([terms(M[(s, p)], b) for p in V1], axis=0)         # (25, K+1)
            kbar[str(s)] = {str(st): float((np.arange(K + 1) * t[st]).sum() / t[st].sum()) for st in (0, 6, 12, 18, 24)}
        res["Q3"][f"kbar_beta{b}"] = kbar
    res["Q3"]["m_k"] = {str(s): {str(st): np.mean([M[(s, p)][st, :8] for p in V1], axis=0).round(4).tolist()
                                 for st in PROFILE_STATES} for s in PROFILE_STEPS}
    write_record(out / "results.json", res, require=["Q1", "Q2", "Q3"])
    print(json.dumps(ka))
    for b, r in res["Q1"].items():
        print(f"β={b}: V {[int(x) for x in r['V']]}  d4a {r['d4a']['reading']} {r['d4a']['step']}")
    for b, rows in res["Q2"].items():
        for s, r in rows.items():
            print(f"Q2 β={b} step {s}: {r}")
    for b in ("1.0", "3.5"):
        print(f"k̄ β={b}:", json.dumps(res["Q3"][f"kbar_beta{b}"]))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
