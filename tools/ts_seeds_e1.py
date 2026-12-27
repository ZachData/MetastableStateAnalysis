"""`MATH_TRAINING_SYMMETRY.md` §18 (tier 1, description): on every seed, does the symmetric fraction leave random before
the conserved imbalance moves? Weights only, CPU.

    python -m tools.ts_seeds_e1 run    # data/ts/q11e1/<size>.json, resumes per (seed, step)
    python -m tools.ts_seeds_e1 read   # the planted checks, then data/ts/q11e1/reading.json (needs §17's reading)

The dates of the symmetric fraction are §17's (``data/ts/q11/reading.json``).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from tools import ts_invariants as ti
from tools import ts_seeds as ts

STEPS = (0, 16, 128, 256, 512, 1000, 2000, 4000)
PEAK = {"pythia-70m": 1e-3, "pythia-160m": 6e-4, "pythia-410m": 3e-4}
BAR = 0.1                                             # placed (§18), on the kept-quantity ratio
NULL_STEP = 16
KNOWN_TOL = 1e-9


class E1Error(RuntimeError):
    pass


def out_dir() -> Path:
    return ts.out_dir().parent / "q11e1"


def moved(P_t: np.ndarray, P_0: np.ndarray, keep: float) -> float:
    """‖Ψ_t − keep·Ψ_0‖ / ‖keep·Ψ_0‖."""
    return float(np.linalg.norm(P_t - keep * P_0) / np.linalg.norm(keep * P_0))


def head_row(f: Dict, f0: Dict, keep: float) -> Dict[str, float]:
    """§13's δ and §18's ratio for one head, OV and non-rotary QK."""
    r = ti.ROT
    out = {}
    for kind, (a, b, a0, b0) in {
            "ov": (f["V"], f["O"].T, f0["V"], f0["O"].T),
            "qk": (f["Q"][r:], f["K"][r:], f0["Q"][r:], f0["K"][r:])}.items():
        P, P0 = ti.psi(a, b), ti.psi(a0, b0)
        out[f"delta_{kind}"] = ti.drift(P, P0, keep, ti.scale(a, b))
        out[f"moved_{kind}"] = moved(P, P0, keep)
    return out


def toy(steps: int = 3000, seed: int = 0, eta: float = 1e-2) -> Dict:
    """§13's factored toy (M = O V fitted to a random target) read by §18's ratio: gradient descent with decay must stay
    below the bar, AdamW on the same problem must pass it."""
    rng = np.random.default_rng(seed)
    d, k, lam = 64, 8, ti.LAM
    Tm = rng.standard_normal((d, k)) @ rng.standard_normal((k, d)) / d
    O0 = rng.standard_normal((d, k)) * 0.01
    V0 = rng.standard_normal((k, d)) * math.sqrt(2 / (5 * d))
    res = {}
    for name in ("gd", "adamw"):
        O, V = O0.copy(), V0.copy()
        m, v = [np.zeros_like(O), np.zeros_like(V)], [np.zeros_like(O), np.zeros_like(V)]
        for t in range(1, steps + 1):
            E = O @ V - Tm
            g = [E @ V.T, O.T @ E]
            if name == "gd":
                O, V = O * (1 - eta * lam) - eta * g[0], V * (1 - eta * lam) - eta * g[1]
                continue
            new = []
            for j, (p, gj) in enumerate(zip((O, V), g)):
                m[j] = 0.9 * m[j] + 0.1 * gj
                v[j] = 0.95 * v[j] + 0.05 * gj ** 2
                step = (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.95 ** t)) + 1e-8)
                new.append(p * (1 - eta * lam) - eta * step)
            O, V = new
        res[name] = moved(ti.psi(V, O.T), ti.psi(V0, O0.T), math.exp(-2 * lam * eta * steps))
    res["pass"] = bool(res["gd"] < BAR < res["adamw"])
    return res


def run_sha() -> str:
    src = "".join(inspect.getsource(x) for x in (moved, head_row, run, ts.repo_name, ts.Weights, ts.layers_of,
                                                 ts.shape_of))
    src += repr(sorted(PEAK.items()))                                     # the schedule each cell's `keep` comes from
    return hashlib.sha256(Path(ti.__file__).read_bytes() + src.encode()).hexdigest()[:12]


def run(out: Path) -> None:
    from core.records import write_record
    for size in ts.SIZES:
        L, nh = ts.shape_of(ts.SIZES[size])
        path = out / f"{size}.json"
        rec = json.loads(path.read_text()) if path.exists() else {"size": size, "code": run_sha(), "init_rev": {},
                                                                  "cells": {}}
        if rec["code"] != run_sha():
            raise E1Error(f"{path} was written by code {rec['code']}; move it aside")
        rec.pop("_populated", None)                        # the writer refuses its own counts handed back
        for seed in ts.SEEDS:
            if all(f"{seed}.{t}" in rec["cells"] for t in STEPS[1:]):
                continue
            w0 = ts.Weights(size, seed, 0)
            first = rec["init_rev"].setdefault(str(seed), w0.rev)
            if first != w0.rev:                             # every cell's kept quantity and δ subtract this init
                raise E1Error(f"{size} seed {seed}: the init is revision {w0.rev}; the record's is {first}")
            init = [ts.layers_of(w0, l) for l in range(L)]             # once a layer: head factors are views of it
            heads0 = [[ti.head_factors(*init[l], nh, h) for h in range(nh)] for l in range(L)]
            for t in STEPS[1:]:
                if f"{seed}.{t}" in rec["cells"]:
                    continue
                w = ts.Weights(size, seed, t)
                keep = math.exp(-2 * ti.LAM * ti.tau1(t, PEAK[size]))
                rows = []
                for l in range(L):
                    now = ts.layers_of(w, l)
                    rows += [head_row(ti.head_factors(*now, nh, h), heads0[l][h], keep) for h in range(nh)]
                rec["cells"][f"{seed}.{t}"] = {"rev": w.rev, "keep": keep,
                                               "heads": {k: [r[k] for r in rows] for k in rows[0]}}
                write_record(path, rec, require=["cells"])
                print(f"{size} seed {seed} step {t:>5}: moved ov {np.median([r['moved_ov'] for r in rows]):.3f} "
                      f"qk {np.median([r['moved_qk'] for r in rows]):.3f}", flush=True)


def medians(rec: Dict, key: str) -> np.ndarray:
    """(seeds, steps after 0) of the median head; refuses a missing cell or a non-finite number."""
    missing = [f"{s}.{t}" for s in ts.SEEDS for t in STEPS[1:] if f"{s}.{t}" not in rec["cells"]]
    if missing:
        raise E1Error(f"{rec['size']}: no record for {missing[0]}; `run` resumes")
    x = np.array([[np.median(rec["cells"][f"{s}.{t}"]["heads"][key]) for t in STEPS[1:]] for s in ts.SEEDS], float)
    if not np.isfinite(x).all():
        raise E1Error(f"{rec['size']} {key}: not finite")
    return x


def order(t_sym: Sequence, t_imb: Sequence) -> Dict:
    """Per seed: was the fraction's date before, at, or after the imbalance's? None or "never" is after every step."""
    inf = 10 ** 9
    a = [(inf if s in (None, "never") else s, inf if i is None else i) for s, i in zip(t_sym, t_imb)]
    n = {"fraction_first": sum(s < i for s, i in a), "same_step": sum(s == i for s, i in a),
         "imbalance_first": sum(s > i for s, i in a)}
    words = {"fraction_first": "fraction first", "same_step": "same step", "imbalance_first": "imbalance first"}
    hit = [words[k] for k, v in n.items() if v >= ts.AGREE]
    return {**n, "label": hit[0] if hit else "depends on the seed"}


def checks(recs: Dict[str, Dict], known: Dict[str, Optional[Dict]]) -> Dict:
    out: Dict = {"toy": toy(), "sizes": {}}
    for size, rec in recs.items():
        c: Dict = {"null_max": max(float(medians(rec, f"moved_{k}")[:, STEPS[1:].index(NULL_STEP)].max())
                                   for k in ("ov", "qk"))}
        if known.get(size) is not None:
            worst = 0.0
            for t in STEPS[1:]:
                for k in ("ov", "qk"):
                    a = np.asarray(rec["cells"][f"0.{t}"]["heads"][f"delta_{k}"], float)
                    b = np.asarray(known[size]["steps"][str(t)]["heads"][f"e1_{k}"], float)
                    worst = max(worst, float(np.max(np.abs(a - b))))
            c["known_max_diff"] = worst
        c["pass"] = bool(c["null_max"] < BAR and c.get("known_max_diff", 0.0) <= KNOWN_TOL)
        out["sizes"][size] = c
    out["pass"] = bool(out["toy"]["pass"] and all(c["pass"] for c in out["sizes"].values()))
    return out


def read(out: Path, q11: Path) -> Dict:
    from core.records import write_record
    recs, known, inputs = {}, {}, {}
    for size in ts.SIZES:
        p = out / f"{size}.json"
        if not p.exists():
            raise E1Error(f"{p}: run it first")
        recs[size] = json.loads(p.read_text())
        if recs[size]["code"] != run_sha():
            raise E1Error(f"{p} was written by code {recs[size]['code']}")
        inputs[size] = ts.file_sha(p)
        known[size] = ts.known_record(q11.parent / "x16", size)
    sym = json.loads((q11 / "reading.json").read_text())["sizes"]
    res: Dict = {"code": ts.file_sha(Path(__file__)), "inputs": inputs, "q11_reading": ts.file_sha(q11 / "reading.json"),
                 "checks": checks(recs, known), "sizes": {}}
    if not res["checks"]["pass"]:
        raise E1Error(f"a planted check failed: {res['checks']}")
    for size, rec in recs.items():
        res["sizes"][size] = {}
        for k in ("ov", "qk"):
            imb = [ti.first_over(list(zip(STEPS[1:], row)), BAR) for row in medians(rec, f"moved_{k}")]
            dlt = [ti.first_over(list(zip(STEPS[1:], row)), BAR) for row in medians(rec, f"delta_{k}")]
            res["sizes"][size][k] = {
                **order(sym[size]["order"][f"t_{k}"], imb), "t_sym": sym[size]["order"][f"t_{k}"],
                "t_imbalance": ["never" if t is None else t for t in imb],
                "t_delta_beside": ["never" if t is None else t for t in dlt],
                "moved_median_over_seeds": dict(zip(map(str, STEPS[1:]),
                                                    np.median(medians(rec, f"moved_{k}"), axis=0).tolist()))}
    write_record(out / "reading.json", res, require=["sizes"])
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("run", "read"))
    a = ap.parse_args(argv)
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "run":
        run(out)
        return 0
    res = read(out, ts.out_dir())
    for size, v in res["sizes"].items():
        for k, r in v.items():
            print(f"{size} {k}: {r['label']} (fraction first {r['fraction_first']}, same {r['same_step']}, "
                  f"imbalance first {r['imbalance_first']}); t_sym {sorted(set(map(str, r['t_sym'])))} t_imb "
                  f"{sorted(set(map(str, r['t_imbalance'])))} δ>0.1 {sorted(set(map(str, r['t_delta_beside'])))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
