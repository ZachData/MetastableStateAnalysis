"""C5 M1d: the energy's dates and drops without repeated tokens: a deduplicated cloud (`design-C5m1d.md`, frozen before any output).

Per (seed, step, prompt) one float32 forward pass; arms: full (all rows), dedup (first occurrence of each token id), sub (3 random
subsets of the dedup size, repeats allowed); frames raw and cen; moments m_k, k = 1…24 (float64).  On seeds 0/1/4 at steps 512 and
1000 the Gaussian-matched null and its surrogate (C5 M1n's) are also drawn for the dedup cloud.

    HF_HOME=… python -m trackC_writeup.c5_m1d run  --out <dir> [--seeds 0 1 …]    # GPU pass
    python -m trackC_writeup.c5_m1d read --out <dir>      # known answers, Q1–Q4; refuses unless they hold
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, Sequence

import numpy as np

from core.records import write_record
from trackA_force import a3
from trackA_force.a1a import DATA, REPO, STEPS, V1
from trackA_force.a5_seeds import MAX_TOKENS, TOKENIZER, repo_for
from trackC_writeup import c2_aniso
from trackC_writeup import c5_m1n as m1n
from trackC_writeup.c5_m1_moments import K, energy, n_viol
from trackC_writeup.c5_m1x import moments

SEEDS = tuple(range(10))
BETAS = (1.0, 3.5)
FRAMES = ("raw", "cen")
N_SUB = 3
ARMS = ("full", "dedup") + tuple(f"sub{i}" for i in range(N_SUB))
Q4_SEEDS, Q4_STEPS = (0, 1, 4), (512, 1000)
Q4_BETA = 3.5
BAR = 8                    # placed: of 10 seeds (as C5 M1x)
NOT_READ = 5               # placed: of 10 seeds with no plateau
PLATEAU_STEPS = (1000, 2000, 4000)
M1X = DATA / "trackC" / "c5m1x" / "2026-12-13"
M1N = DATA / "trackC" / "c5m1n" / "2026-12-13"


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1d.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


# ---------------------------------------------------------------- pure: the row sets

def keep_dedup(ids: Sequence[int]) -> np.ndarray:
    """Positions of the first occurrence of each token id, in position order (position 0 is always kept)."""
    seen, keep = set(), []
    for i, t in enumerate(ids):
        if t not in seen:
            seen.add(t)
            keep.append(i)
    return np.array(keep, int)


def keep_sub(prompt: str, draw: int, n: int, n_u: int) -> np.ndarray:
    """A random subset of n_u of the n positions (without replacement, repeated ids allowed), fixed per (prompt, draw)."""
    seed = int(hashlib.sha256(f"{prompt}|{draw}".encode()).hexdigest()[:8], 16)
    return np.sort(np.random.default_rng(seed).choice(n, size=n_u, replace=False))


def arm_rows(prompt: str, ids: Sequence[int]) -> Dict[str, np.ndarray]:
    n = len(ids)
    d = keep_dedup(ids)
    return {"full": np.arange(n), "dedup": d, **{f"sub{i}": keep_sub(prompt, i, n, len(d)) for i in range(N_SUB)}}


def frame_clouds(U32s: Sequence[np.ndarray], rows: np.ndarray, fr: str) -> list:
    """The cloud of each state restricted to `rows`; cen = centred over the kept rows and re-normalised."""
    return [(U[rows] if fr == "raw" else c2_aniso.centred(U[rows])) for U in U32s]


def series_moments(clouds: Sequence[np.ndarray], fr: str) -> list:
    return [moments((U @ U.T).astype(np.float64) if fr == "raw" else U @ U.T) for U in clouds]


# ---------------------------------------------------------------- the pass

def check_populated(rec: dict) -> None:
    for arm in ARMS:
        for fr in FRAMES:
            m = np.asarray(rec["m"][arm][fr], float)
            if m.shape != (25, K) or not np.all(np.isfinite(m)):
                raise Refused(f"{rec.get('seed')} {rec.get('step')} {rec.get('prompt')}: m {arm} {fr} {m.shape}")
    rows = rec["rows"]
    if len(rows["dedup"]) < 2 or len(rows["dedup"]) > rec["n"] or rows["dedup"][0] != 0:
        raise Refused(f"{rec.get('prompt')}: dedup rows {len(rows['dedup'])} of {rec['n']}")
    for i in range(N_SUB):
        if len(rows[f"sub{i}"]) != len(rows["dedup"]):
            raise Refused(f"{rec.get('prompt')}: sub{i} has {len(rows[f'sub{i}'])} rows, dedup {len(rows['dedup'])}")
    if "null" in rec:
        for fr in FRAMES:
            a = np.asarray(rec["null"][fr]["mn"], float)
            if a.shape != (25, K) or not np.all(np.isfinite(a)) or set(rec["null"][fr]["surr"]) != {str(b) for b in m1n.BETAS}:
                raise Refused(f"{rec.get('prompt')}: null {fr} malformed")


def one_pass(model, tok, prompt: str, device, seed: int, step: int) -> dict:
    import torch
    from core.config import PROMPTS
    from core.models import layernorm_to_sphere
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    with torch.no_grad():
        o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    U32s = [layernorm_to_sphere(h[0].to(torch.float32).cpu()).numpy() for h in o.hidden_states]
    rows = arm_rows(prompt, ids)
    rec = {"prompt": prompt, "n": len(ids), "n_unique": int(len(rows["dedup"])), "ids_sha": hashlib.sha256(str(ids).encode()).hexdigest()[:12],
           "rows": {a: r.tolist() for a, r in rows.items() if a in ("dedup", "sub0", "sub1", "sub2")}, "m": {a: {} for a in ARMS}}
    dedup_clouds = {}
    for arm in ARMS:
        for fr in FRAMES:
            cl = frame_clouds(U32s, rows[arm], fr)
            rec["m"][arm][fr] = series_moments(cl, fr)
            if arm == "dedup":
                dedup_clouds[fr] = cl
    if seed in Q4_SEEDS and step in Q4_STEPS:
        rec["null"] = {}
        for fr in FRAMES:
            ns = m1n.null_and_surrogate(dedup_clouds[fr], seed=seed * 100003 + step, device="cuda")
            rec["null"][fr] = {"mn": ns["mn"].tolist(), "sd": ns["sd"].tolist(), "surr": ns["surr"]}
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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1d.md", "code": code_sha(), "K": K, "seeds": list(a.seeds),
                 "steps": list(STEPS), "prompts": list(V1), "frames": list(FRAMES), "arms": list(ARMS), "q4_seeds": list(Q4_SEEDS),
                 "q4_steps": list(Q4_STEPS), "dtype": "float32", "tf32": False, "hf_home": os.environ.get("HF_HOME", "")},
                 require=["steps"])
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
            for p in todo:
                rec = one_pass(model, tok, p, device, seed, step)
                rec.update(seed=seed, step=step, code=code_sha())
                check_populated(rec)
                write_record(rec_path(out, seed, step, p), rec, require=["m"], indent=None)
                if first:
                    e = energy(np.array(rec["m"]["dedup"]["cen"]), 1.0)
                    print(f"first record populated: seed {seed} step {step} {p} n {rec['n']} n_unique {rec['n_unique']} "
                          f"E1 cen dedup[0] {e[0]:.6f} [-1] {e[-1]:.6f}; full raw [-1] {energy(np.array(rec['m']['full']['raw']), 1.0)[-1]:.6f}",
                          flush=True)
                    first = False
            del model
            torch.cuda.empty_cache()
        print(f"seed {seed} done ({time.time() - t0:.0f} s)", flush=True)
    return 0


# ---------------------------------------------------------------- the reading

def load(out: Path, seeds: Sequence[int] = SEEDS) -> Dict[tuple, dict]:
    M = {}
    for seed in seeds:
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
    """K1: the full cloud's moments equal C5 M1x's, to 1e-9 relative; K2: dedup rows distinct ids by construction (sizes, position 0,
    sub sizes) — checked in `check_populated`; here also n_unique ≤ n and the ids' hash equals M1x's."""
    worst, n_chk, unique_frac = 0.0, 0, []
    for (seed, s, p), r in M.items():
        ref = json.loads((M1X / f"seed{seed}" / "records" / f"step{s}_{p}.json").read_text())
        if ref["ids_sha"] != r["ids_sha"] or ref["n"] != r["n"]:
            raise Refused(f"{seed} {s} {p}: token ids differ from C5 M1x's")
        for fr in FRAMES:
            a, b = np.array(r["m"]["full"][fr]), np.array(ref["m_" + fr])
            worst = max(worst, float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))))
            n_chk += 1
        unique_frac.append(r["n_unique"] / r["n"])
    if worst > 1e-9:
        raise Refused(f"K1 fails: the full cloud's moments differ from C5 M1x's by {worst:.2e} relative (tol 1e-9)")
    by_prompt = {p: float(np.mean([M[(0, 512, p)]["n_unique"] / M[(0, 512, p)]["n"]])) for p in V1}
    return {"K1_full_vs_c5m1x_worst_rel": worst, "n_checked": n_chk, "unique_fraction_by_prompt": by_prompt,
            "unique_fraction_min_max": [min(unique_frac), max(unique_frac)]}


def v_series(M: dict, seed: int, arm: str, fr: str, beta: float) -> np.ndarray:
    return np.array([sum(n_viol(energy(np.array(M[(seed, s, p)]["m"][arm][fr]), beta)) for p in V1) for s in STEPS], float)


def date_of(v: np.ndarray) -> dict:
    d = a3.d4a(v)
    return {"step": d["step"], "reading": d["reading"], "plateau_median": d["plateau_median"]}


def survival(full: Sequence, other: Sequence) -> dict:
    """The design's Q2 rule over seeds. `full`, `other`: the date dicts per seed."""
    n = len(full)
    n_none = sum(o["reading"] != "located" for o in other)
    same = sum(o["step"] == f["step"] and o["reading"] == "located" for f, o in zip(full, other))
    diff = n - same
    if n_none >= NOT_READ:
        lab = "not read"
    elif same >= BAR:
        lab = "survives"
    elif diff >= BAR:
        lab = "moves"
    else:
        lab = "mixed"
    return {"label": lab, "n_same": same, "n_differ": diff, "n_no_plateau": n_none}


def plateau_ratio(v_other: np.ndarray, v_full: np.ndarray) -> float:
    ix = [STEPS.index(s) for s in PLATEAU_STEPS]
    f = float(np.median(v_full[ix]))
    return float(np.median(v_other[ix]) / f) if f > 0 else float("nan")


def q4(M: dict) -> dict:
    out = {}
    for fr in FRAMES:
        cells = {}
        for step in Q4_STEPS:
            for seed in Q4_SEEDS:
                real = [d for p in V1 for d in m1n.drop_stats(np.array(M[(seed, step, p)]["m"]["dedup"][fr]),
                                                              np.array(M[(seed, step, p)]["null"][fr]["mn"]), Q4_BETA)]
                surr = [d for p in V1 for d in M[(seed, step, p)]["null"][fr]["surr"][str(Q4_BETA)]]
                cells.setdefault(str(step), {})[str(seed)] = m1n.excess(m1n.cell_of(real), m1n.cell_of(surr))
        out[fr] = {"cells": cells, "labels": {}}
        for step in Q4_STEPS:
            labs = {s: m1n.label(c) for s, c in cells[str(step)].items()}
            out[fr]["labels"][str(step)] = {"per_seed": labs, "sentence": m1n.sentence(list(labs.values()))}
    return out


def beside_full(fr: str, step: int) -> dict:
    """C5 M1n's E_D on the full cloud (beside)."""
    f = M1N / "results.json"
    if not f.exists():
        return {}
    r = json.loads(f.read_text())
    cells = r["cells"][f"{fr}_beta{Q4_BETA}"][str(step)]
    return {s: (None if c.get("thin") else c["E_D"]) for s, c in cells.items()}


def read(a) -> int:
    out = Path(a.out)
    pl = planted_checks()
    M = load(out)
    ka = known_answers(M)
    res = {"planted": pl, "known_answers": ka, "code": code_sha(), "Q1": {}, "Q2": {}, "Q3": {}, "Q4": None}
    for fr in FRAMES:
        for b in BETAS:
            key = f"{fr}_beta{b}"
            V = {arm: {s: v_series(M, s, arm, fr, b) for s in SEEDS} for arm in ARMS if arm != "full" and not arm.startswith("sub")}
            V["full"] = {s: v_series(M, s, "full", fr, b) for s in SEEDS}
            V["sub"] = {s: np.mean([v_series(M, s, f"sub{i}", fr, b) for i in range(N_SUB)], axis=0) for s in SEEDS}
            dates = {arm: [date_of(V[arm][s]) for s in SEEDS] for arm in V}
            res["Q1"][key] = {arm: {"V": {str(s): V[arm][s].tolist() for s in SEEDS}, "dates": [d["step"] for d in dates[arm]],
                                    "readings": [d["reading"] for d in dates[arm]]} for arm in V}
            res["Q2"][key] = {"dedup": survival(dates["full"], dates["dedup"]), "sub": survival(dates["full"], dates["sub"])}
            for arm in ("dedup", "sub"):
                r = [plateau_ratio(V[arm][s], V["full"][s]) for s in SEEDS]
                fin = [x for x in r if np.isfinite(x)]
                res["Q3"].setdefault(key, {})[arm] = {"per_seed": r, "min_median_max": ([min(fin), float(np.median(fin)), max(fin)] if fin else None)}
    res["Q4"] = q4(M)
    res["Q4_beside_full_E_D"] = {f"{fr}_step{st}": beside_full(fr, st) for fr in FRAMES for st in Q4_STEPS}
    write_record(out / "results.json", res, require=["Q2"])
    print(json.dumps(ka))
    print(json.dumps(pl["checks"]))
    for key, v in res["Q2"].items():
        print("Q2", key, "dedup", json.dumps(v["dedup"]), "sub", json.dumps(v["sub"]))
        print("  dates full", res["Q1"][key]["full"]["dates"], "dedup", res["Q1"][key]["dedup"]["dates"], "sub", res["Q1"][key]["sub"]["dates"])
        print("  Q3", json.dumps({a_: (x["min_median_max"] and [round(y, 3) for y in x["min_median_max"]]) for a_, x in res["Q3"][key].items()}))
    for fr in FRAMES:
        for st in Q4_STEPS:
            lab = res["Q4"][fr]["labels"][str(st)]
            print("Q4", fr, st, json.dumps(lab), "full E_D beside", json.dumps(res["Q4_beside_full_E_D"][f"{fr}_step{st}"]))
            for s, c in res["Q4"][fr]["cells"][str(st)].items():
                print("   seed", s, "thin" if c["thin"] else {k: round(x, 3) for k, x in c.items() if k in ("E_D", "D", "D_surrogate", "rho", "rho_surrogate")}, c.get("drops_real"))
    return 0


# ---------------------------------------------------------------- K3: planted

def _series_with_pairs(seed: int = 0, n_u: int = 100, d: int = 64, T: int = 25, parting: bool = True):
    """2·n_u rows: token 2j and 2j+1 share an id; ids differ across j.  The pair's two directions start identical and part
    steadily when ``parting``; the remaining structure is fixed."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n_u, d))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    noise = rng.normal(size=(n_u, d))
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    ids = np.repeat(np.arange(n_u), 2)
    out = []
    for t in range(T):
        s = 3.0 * t / (T - 1) if parting else 0.0
        a = base
        b = base + s * noise
        b = b / np.linalg.norm(b, axis=1, keepdims=True)
        X = np.empty((2 * n_u, d))
        X[0::2], X[1::2] = a, b
        out.append(X.astype(np.float32))
    return out, ids.tolist()


def planted_checks() -> dict:
    """K3: a cloud whose only decay is identical-id pairs parting loses its drops under dedup and keeps them under sub; a cloud
    with no repeated ids has dedup == full."""
    cl, ids = _series_with_pairs()
    rows = arm_rows("planted", ids)
    out = {}
    for arm in ("full", "dedup", "sub0"):
        m = np.array(series_moments(frame_clouds(cl, rows[arm], "raw"), "raw"))
        out[arm] = int(n_viol(energy(m, 3.5)))
    cl2, _ = _series_with_pairs(parting=False)
    uniq = list(range(len(cl2[0])))
    same_rows = np.array_equal(arm_rows("x", uniq)["dedup"], np.arange(len(uniq)))
    ok = {"pairs_full_has_drops": out["full"] > 0, "pairs_dedup_has_none": out["dedup"] == 0,
          "pairs_sub_keeps_drops": out["sub0"] > 0, "no_repeats_dedup_is_full": bool(same_rows)}
    if not all(ok.values()):
        raise Refused(f"planted checks (K3) fail: {ok}; V by arm {out}")
    return {"checks": ok, "V_by_arm": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
