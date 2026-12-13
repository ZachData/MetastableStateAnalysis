"""C5 M1x: E_β's moment profile on the ten 410m seeds, in three frames (`design-C5m1x.md`, frozen before any output).

Frames: raw (C5 M1's), cen (token-centred, re-normalised: `c2_aniso.centred`), ln1 (each block's unit LN1 frame,
positions 1…n−1: `a1a.frame`).  E_β = ½ Σ_k β^(k−1) m_k / k!, m_k = mean over all n² pairs of ⟨x_i,x_j⟩^k.

    HF_HOME=<HDD_1TB>/mets_data/hf python -m trackC_writeup.c5_m1x run  --out <dir> [--seeds 0 1 ...]   # GPU
    python -m trackC_writeup.c5_m1x read --out <dir>      # Q1–Q4 and the sentence's rule; refuses unless K1–K6 hold
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.records import write_record
from trackA_force import a3
from trackA_force.a1a import DATA, REPO, STEPS, V1, frame
from trackA_force.a5_seeds import ENERGY_TOL, MAX_TOKENS, TOKENIZER, repo_for
from trackC_writeup import c2_aniso
from trackC_writeup.c5_m1_moments import K, drop_split, energy, n_viol, terms

SEEDS = tuple(range(10))
BETAS = (1.0, 3.5, 5.0)
FRAMES = ("raw", "cen", "ln1")
SHAPE = {"raw": (25, K), "cen": (25, K), "ln1": (24, K)}
DROP_STEPS = (128, 256, 512, 1000)
THIN = 10                  # placed: a cell with fewer drops is not read
SENTENCE_BAR = 8           # placed: of 10 seeds
KBAR_STATES = (6, 12, 18)
KBAR_STEPS = (512, 1000)
TRUNC_TOL = 1e-7

M1_RECS = DATA / "trackC" / "c5m1" / "2026-12-11" / "records"
A5_DIRS = {0: DATA / "trackA" / "a5" / "2026-10-20-u1" / "seed0",
           **{s: DATA / "trackA" / "a5" / "2026-10-20-u2" / f"seed{s}" for s in range(1, 6)}}
C2U3S = DATA / "trackC" / "c2u3s" / "2026-10-22-run"
C2U3_SEED0 = DATA / "trackC" / "c2u3" / "2026-10-22-run"


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1x.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


# ---------------------------------------------------------------- pure

def moments(G: np.ndarray) -> List[float]:
    """m_k = mean over all pairs of G^k, k = 1…K (float64, by running product)."""
    G = np.asarray(G, np.float64)
    P, out = G.copy(), []
    for _ in range(K):
        out.append(float(P.mean()))
        P = P * G
    return out


def cloud_moments(U: np.ndarray) -> List[float]:
    U = np.asarray(U, np.float64)
    return moments(U @ U.T)


def check_populated(rec: dict) -> None:
    for f in FRAMES:
        m = np.asarray(rec["m_" + f], float)
        if m.shape != SHAPE[f] or not np.all(np.isfinite(m)):
            raise Refused(f"{rec.get('seed')} {rec.get('step')} {rec.get('prompt')}: m_{f} {m.shape}")
        if np.any(m[:, 0] < -1e-12) or np.any(np.abs(m) > 1 + 1e-9) or np.any(m[:, 1::2] < -1e-12):
            raise Refused(f"{rec.get('seed')} {rec.get('step')} {rec.get('prompt')}: m_{f} outside [−1, 1] or an even moment < 0")


# ---------------------------------------------------------------- the pass

def one_pass(model, tok, prompt: str, ln: dict, device) -> dict:
    import torch
    from core.config import PROMPTS
    from core.models import layernorm_to_sphere
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    with torch.no_grad():
        o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    hs = [h[0].to(torch.float32).cpu() for h in o.hidden_states]
    m_raw, m_cen, m_ln1 = [], [], []
    for h in hs:
        U32 = layernorm_to_sphere(h).numpy()
        m_raw.append(moments((U32 @ U32.T).astype(np.float64)))
        m_cen.append(cloud_moments(c2_aniso.centred(U32)))
    for L in range(len(hs) - 1):
        m_ln1.append(cloud_moments(frame(hs[L].numpy()[1:], ln["w"][L], ln["b"][L], ln["eps"])))
    return {"prompt": prompt, "n": len(ids), "ids_sha": hashlib.sha256(str(ids).encode()).hexdigest()[:12],
            "m_raw": m_raw, "m_cen": m_cen, "m_ln1": m_ln1}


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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1x.md", "code": code_sha(), "K": K,
                 "seeds": list(a.seeds), "steps": list(STEPS), "prompts": list(V1), "frames": list(FRAMES),
                 "dtype": "float32", "tf32": False, "hf_home": os.environ.get("HF_HOME", "")}, require=["steps"])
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
            if next(model.parameters()).dtype != torch.float32:
                raise Refused(f"seed {seed} step {step}: weights are not float32")
            ln = {"w": [l.input_layernorm.weight.detach().double().cpu().numpy() for l in model.gpt_neox.layers],
                  "b": [l.input_layernorm.bias.detach().double().cpu().numpy() for l in model.gpt_neox.layers],
                  "eps": float(model.gpt_neox.layers[0].input_layernorm.eps)}
            for p in todo:
                rec = one_pass(model, tok, p, ln, device)
                rec.update(seed=seed, step=step, code=code_sha())
                check_populated(rec)
                write_record(rec_path(out, seed, step, p), rec, require=["m_raw", "m_cen", "m_ln1"], indent=None)
                if first:
                    print(f"first record populated: seed {seed} step {step} {p} n {rec['n']} "
                          f"E1 raw[0] {energy(np.array(rec['m_raw']), 1.0)[0]:.6f} "
                          f"cen[-1] {energy(np.array(rec['m_cen']), 1.0)[-1]:.6f} "
                          f"ln1 E3.5[-1] {energy(np.array(rec['m_ln1']), 3.5)[-1]:.6f}", flush=True)
                    first = False
            del model
            torch.cuda.empty_cache()
        print(f"seed {seed} done ({time.time() - t0:.0f} s)", flush=True)
    return 0


# ---------------------------------------------------------------- the reading

def load(out: Path) -> Dict[tuple, Dict[str, np.ndarray]]:
    M = {}
    for seed in SEEDS:
        for s in STEPS:
            for p in V1:
                f = rec_path(out, seed, s, p)
                if not f.exists():
                    raise Refused(f"{f}: missing")
                r = json.loads(f.read_text())
                check_populated(r)
                M[(seed, s, p)] = {fr: np.array(r["m_" + fr]) for fr in FRAMES}
    return M


def _rel(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.abs(b)))


def known_answers(M: dict) -> dict:
    worst = {"K1": 0.0, "K2": 0.0, "K3": 0.0, "K4": 0.0}
    v_diff, n_chk = [], {"K1": 0, "K2": 0, "K3": 0, "K4": 0}
    trunc = 0.0
    for (seed, s, p), d in M.items():
        for fr in FRAMES:
            trunc = max(trunc, float((terms(d[fr], 5.0)[..., -1] / energy(d[fr], 5.0)).max()))
        e1 = energy(d["raw"], 1.0)
        if seed == 0:
            ref = energy(np.array(json.loads((M1_RECS / f"step{s}_{p}.json").read_text())["m"]), 1.0)
            worst["K1"] = max(worst["K1"], _rel(e1, ref)); n_chk["K1"] += 1
        c2 = (C2U3_SEED0 if seed == 0 else C2U3S / f"seed{seed}") / "records" / f"step{s}_{p}.json"
        r2 = json.loads(c2.read_text())
        worst["K3"] = max(worst["K3"], _rel(energy(d["cen"], 1.0), r2["e1c"])); n_chk["K3"] += 1
        ref_e1 = r2["e1"]
        if seed in A5_DIRS:
            r5 = json.loads((A5_DIRS[seed] / "records" / f"step{s}_{p}.json").read_text())
            ref_e1 = r5["e1"]
            worst["K4"] = max(worst["K4"], _rel(energy(d["ln1"], 3.5), r5["e35"])); n_chk["K4"] += 1
        worst["K2"] = max(worst["K2"], _rel(e1, ref_e1)); n_chk["K2"] += 1
        v_diff.append(n_viol(e1) - n_viol(ref_e1))
    bad = {k: w for k, w in worst.items() if w > ENERGY_TOL}
    if bad or any(v_diff) or trunc > TRUNC_TOL:
        raise Refused(f"known answers fail: worst relative differences {worst} (tol {ENERGY_TOL}), "
                      f"V differences {sum(map(abs, v_diff))}, truncation {trunc:.2e} (tol {TRUNC_TOL})")
    return {"worst_rel": worst, "n_checked": n_chk, "k24_over_E5_max": trunc, "V_beta1_differences": 0,
            "K4_seeds": sorted(A5_DIRS)}


def v_series(M: dict, seed: int, frame_: str, beta: float) -> np.ndarray:
    return np.array([sum(n_viol(energy(M[(seed, s, p)][frame_], beta)) for p in V1) for s in STEPS], float)


def cell(M: dict, seed: int, frame_: str, beta: float, step: int) -> dict:
    drops = [d for p in V1 for d in drop_split(M[(seed, step, p)][frame_], beta)]
    n = len(drops)
    if n < THIN:
        return {"drops": n, "thin": True}
    return {"drops": n, "thin": False,
            "median_share": {k: float(np.median([d[f"s{k}"] for d in drops])) for k in ("1", "2", "3p")},
            "k1_over_half": float(np.mean([d["s1"] > 0.5 for d in drops]))}


def sentence(cells_512: Dict[int, dict]) -> dict:
    """The placed rule on raw, β = 3.5, step 512: the median k = 1 share per readable seed."""
    sh = {s: c["median_share"]["1"] for s, c in cells_512.items() if not c["thin"]}
    n_read, n_under = len(sh), sum(v < 0.5 for v in sh.values())
    n_ge = n_read - n_under
    if n_read < SENTENCE_BAR:
        label = "not read"
    elif n_under >= SENTENCE_BAR:
        label = "β = 1 only"
    elif n_ge >= SENTENCE_BAR:
        label = "holds at β = 3.5"
    else:
        label = "mixed"
    return {"label": label, "n_readable": n_read, "n_median_share_under_half": n_under, "shares": sh}


def read(a) -> int:
    out = Path(a.out)
    M = load(out)
    ka = known_answers(M)
    res = {"known_answers": ka, "code": code_sha(), "Q1": {}, "Q2": {}, "Q3": {}, "Q4": {}}
    for fr in FRAMES:
        for b in BETAS:
            key = f"{fr}_beta{b}"
            per = {}
            for seed in SEEDS:
                v = v_series(M, seed, fr, b)
                per[str(seed)] = {"V": v.tolist(), "d4a": a3.d4a(v)}
            dates = [per[str(s)]["d4a"]["step"] for s in SEEDS]
            res["Q1"][key] = {"per_seed": per, "date_counts": {str(d): dates.count(d) for d in sorted(set(dates), key=str)}}
            for step in DROP_STEPS:
                cells = {seed: cell(M, seed, fr, b, step) for seed in SEEDS}
                res["Q2"].setdefault(key, {})[str(step)] = {str(s): c for s, c in cells.items()}
                sh = [c["median_share"]["1"] for c in cells.values() if not c["thin"]]
                res["Q3"].setdefault(key, {})[str(step)] = {
                    "n_readable": len(sh),
                    **({"k1_share_min_median_max": [min(sh), float(np.median(sh)), max(sh)],
                        "n_median_share_at_least_half": int(sum(v >= 0.5 for v in sh))} if sh else {})}
    for fr in ("raw", "cen"):
        for b in (1.0, 3.5):
            tab = {}
            for seed in SEEDS:
                row = {}
                for s in KBAR_STEPS:
                    t = np.mean([terms(M[(seed, s, p)][fr], b) for p in V1], axis=0)
                    row[str(s)] = {str(st): float((np.arange(K + 1) * t[st]).sum() / t[st].sum()) for st in KBAR_STATES}
                tab[str(seed)] = row
            res["Q4"][f"{fr}_beta{b}"] = tab
    res["sentence"] = sentence({seed: cell(M, seed, "raw", 3.5, 512) for seed in SEEDS})
    write_record(out / "results.json", res, require=["Q1", "Q2", "Q3", "Q4", "sentence"])
    print(json.dumps(ka))
    for key, q in res["Q1"].items():
        print(f"Q1 {key}: dates {q['date_counts']}")
    for key, byste in res["Q3"].items():
        for s, r in byste.items():
            print(f"Q3 {key} step {s}: {r}")
    print("sentence:", json.dumps(res["sentence"]))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
