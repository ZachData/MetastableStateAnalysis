"""X16 §8.6 unit 4: from which checkpoint on does a weight matrix move no faster than a random walk?
(`MATH_TRAINING_SYMMETRY.md` §15; weights only, tier 1, description.)

WHY THIS EXISTS
---------------
§8.3 (D3) splits one Adam coordinate's motion into a coherent part, ρ τ₁ (ρ the share of a consistent
sign in the gradient), and a random walk, √τ₂. It read the split on five matrices, cumulative from
step 0, and recommended reading every matrix. This reads ρ per matrix per checkpoint interval (a, b]:

    D = W_b − exp(−λ Δτ₁) W_a,     q² = mean(D²) / Δτ₂

and turns q² into ρ̂ through a calibration that runs the same Adam (β 0.9, 0.95; decay 0.1; the
model's schedule) on coordinates with a planted ρ over the same intervals. An interval is **coherent**
if ρ̂ ≥ RHO_CUT; a matrix's **changeover** is its first interval that is not.

WHAT IT DOES NOT SHOW
---------------------
The calibration's noise is iid Gaussian per step with a fixed scale: minibatch noise with another
tail, or a gradient whose size falls faster than Adam's second moment follows, moves q² for a given
ρ. ρ̂ is an rms over a matrix, so a few coherent coordinates among many diffusive ones read as a
small ρ̂. One seed a model; no forward pass.

RUN: python -m tools.ts_displacement gate | run | read        (CPU; minutes)
"""
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("METS_DATA", str(REPO / "data"))) / "ts" / "disp"
LAM, BETA1, BETA2, EPS = 0.1, 0.9, 0.95, 1e-8
PEAK = {"pythia-70m": 1e-3, "pythia-410m": 3e-4}
SHAPE = {"pythia-70m": 6, "pythia-410m": 24}                     # layers
GRID = (16, 32, 64, 128, 256, 512, 1000, 2000, 4000, 16000, 64000, 143000)   # cached on both models
RHOS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8, 0.95)     # calibration's planted ρ
RHO_CUT = 0.25                                                   # placed (§15): a quarter of full speed
RHO_BESIDE = (0.1, 0.5)                                          # placed: reported beside
BREAK = 512                                                      # ROADMAP §1: the energy break's low end
N_SIM = 2000
KINDS = {"qkv": "attention.query_key_value.weight", "attn_out": "attention.dense.weight",
         "mlp_in": "mlp.dense_h_to_4h.weight", "mlp_out": "mlp.dense_4h_to_h.weight"}
BESIDE = {"embed_in": "gpt_neox.embed_in.weight", "embed_out": "embed_out.weight"}


class DispError(RuntimeError):
    pass


def intervals(grid: Sequence[int] = GRID) -> List[tuple]:
    return list(zip(grid[:-1], grid[1:]))


def rates(n: int, peak: float) -> np.ndarray:
    """NeoX's rate at updates 0 .. n-1 (`tools.ts_weights.lr`)."""
    from tools.ts_weights import lr
    return np.array([lr(i, peak) for i in range(n)])


def clock(lr_: np.ndarray, a: int, b: int) -> tuple:
    return float(lr_[a:b].sum()), float((lr_[a:b] ** 2).sum())


def q2(Wa: np.ndarray, Wb: np.ndarray, d1: float, d2: float) -> float:
    D = Wb - math.exp(-LAM * d1) * Wa
    return float(np.mean(D * D) / d2)


def simulate(rho_at: Callable[[int], np.ndarray], peak: float, seed: int, n: int = N_SIM,
             grid: Sequence[int] = GRID) -> Dict[int, np.ndarray]:
    """AdamW on coordinates with gradient ρ + √(1−ρ²) ξ; `rho_at(i)` gives one ρ per row. The ξ are
    shared by the rows. Returns the rows' weights at every grid step."""
    lr_ = rates(grid[-1], peak)
    rng = np.random.default_rng(seed)
    R = len(rho_at(0))
    th, m, v = np.zeros((R, n)), np.zeros((R, n)), np.zeros((R, n))
    out, want = {}, set(grid)
    b1t = b2t = 1.0
    for i in range(grid[-1]):
        rho = rho_at(i)[:, None]
        g = np.sqrt(1 - rho * rho) * rng.standard_normal(n)
        g += rho
        m *= BETA1
        m += (1 - BETA1) * g
        v *= BETA2
        v += (1 - BETA2) * g * g
        b1t *= BETA1
        b2t *= BETA2
        th *= 1 - lr_[i] * LAM
        th -= (lr_[i] / (1 - b1t)) * m / (np.sqrt(v / (1 - b2t)) + EPS)
        if i + 1 in want:
            out[i + 1] = th.copy()
    return out


def q2_rows(snaps: Dict[int, np.ndarray], peak: float, grid: Sequence[int] = GRID) -> np.ndarray:
    """(rows, intervals) of q²."""
    lr_ = rates(grid[-1], peak)
    cols = []
    for a, b in intervals(grid):
        d1, d2 = clock(lr_, a, b)
        cols.append([q2(snaps[a][r], snaps[b][r], d1, d2) for r in range(len(snaps[a]))])
    return np.array(cols).T


def calibrate(peak: float, seed: int = 0, grid: Sequence[int] = GRID) -> np.ndarray:
    """(len(RHOS), intervals): q² at each planted ρ, held over the whole run."""
    rho = np.array(RHOS)
    tab = q2_rows(simulate(lambda i: rho, peak, seed, grid=grid), peak, grid)
    if not (np.diff(tab, axis=0) > 0).all():
        raise DispError("q² is not increasing in ρ on some interval: the calibration cannot be inverted")
    return tab


def rho_hat(q2s: Sequence[float], tab: np.ndarray) -> List[float]:
    """ρ̂ per interval; 0 below the null's q², the largest planted ρ above the table."""
    return [float(np.interp(x, tab[:, j], RHOS)) for j, x in enumerate(q2s)]


def changeover(rho: Sequence[float], cut: float = RHO_CUT, grid: Sequence[int] = GRID) -> Optional[List[int]]:
    """The first interval whose ρ̂ is below `cut`, or None."""
    for (a, b), r in zip(intervals(grid), rho):
        if r < cut:
            return [a, b]
    return None


def gate(model: str) -> Dict:
    """The planted runs, on a seed the calibration did not use."""
    peak = PEAK[model]
    tab = calibrate(peak)
    plants = {"null": lambda t: 0.0, "drop_at_128": lambda t: 0.5 if t < 128 else 0.0,
              "coherent": lambda t: 0.5, "below": lambda t: 0.1, "above": lambda t: 0.4}
    want = {"null": [16, 32], "drop_at_128": [128, 256], "coherent": None, "below": [16, 32], "above": None}
    names = list(plants)
    snaps = simulate(lambda i: np.array([plants[k](i) for k in names]), peak, seed=1)
    rows = q2_rows(snaps, peak)
    got = {k: changeover(rho_hat(rows[j], tab)) for j, k in enumerate(names)}
    return {"got": got, "want": want, "passes": got == want,
            "rho_hat": {k: rho_hat(rows[j], tab) for j, k in enumerate(names)}}


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def run(model: str, out: Path = OUT) -> Dict:
    from core.records import write_record
    from tools.ts_weights import Ckpt
    peak = PEAK[model]
    g = gate(model)
    if not g["passes"]:
        raise DispError(f"{model}: the gate fails ({g['got']}); no weight is read")
    tab = calibrate(peak)
    lr_ = rates(GRID[-1], peak)
    ck = {t: Ckpt(model, t) for t in GRID}
    names = {f"{k}.{l}": f"gpt_neox.layers.{l}.{n}" for l in range(SHAPE[model]) for k, n in KINDS.items()}
    names.update(BESIDE)
    rec = {"model": model, "code": code_sha(), "peak": peak, "grid": list(GRID), "gate": g,
           "calibration": tab.tolist(), "revs": {str(t): ck[t].rev for t in GRID}, "matrices": {}}
    for name, key in names.items():
        W = [ck[t][key] for t in GRID]
        x = [q2(W[j], W[j + 1], *clock(lr_, a, b)) for j, (a, b) in enumerate(intervals())]
        r = rho_hat(x, tab)
        rec["matrices"][name] = {"q2": x, "rho_hat": r, "changeover": changeover(r),
                                 "beside": {str(c): changeover(r, c) for c in RHO_BESIDE}}
    write_record(out / f"{model}.json", rec, require=["matrices"])
    return rec


def reading(rec: Dict) -> Dict:
    """§15's words for one model, over the per-layer matrices only."""
    fam = {k: v for k, v in rec["matrices"].items() if k not in BESIDE}
    want = SHAPE[rec["model"]] * len(KINDS)
    if len(fam) != want:
        raise DispError(f"{rec['model']}: {len(fam)} matrices of {want}")
    late = sorted(k for k, v in fam.items() if v["changeover"] is None or v["changeover"][1] > BREAK)
    by_kind = {}
    for kind in KINDS:
        ch = [v["changeover"] for k, v in fam.items() if k.rsplit(".", 1)[0] == kind]
        ends = [c[1] if c else None for c in ch]
        by_kind[kind] = {str(e): ends.count(e) for e in sorted(set(ends), key=lambda x: (x is None, x))}
    return {"n": want, "late": late, "words": "precedes the break" if not late else
            f"does not precede the break for {len(late)} of {want}",
            "changeover_end_by_kind": by_kind,
            "beside": {k: rec["matrices"][k]["changeover"] for k in BESIDE},
            "rho_hat_median": [float(np.median([v["rho_hat"][j] for v in fam.values()]))
                               for j in range(len(rec["grid"]) - 1)]}


def read(out: Path = OUT) -> Dict:
    from core.records import write_record
    res = {}
    for model in PEAK:
        rec = json.loads((out / f"{model}.json").read_text())
        if rec["code"] != code_sha():
            raise DispError(f"{model}.json was written by code {rec['code']}, not this file")
        res[model] = reading(rec)
    write_record(out / "reading.json", {"code": code_sha(), "models": res}, require=["models"])
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gate":
        for model in PEAK:
            g = gate(model)
            print(model, "passes" if g["passes"] else "FAILS", json.dumps(g["got"]))
            for k, r in g["rho_hat"].items():
                print(f"  {k:<12}", " ".join(f"{x:.2f}" for x in r))
    elif cmd == "run":
        for model in PEAK:
            print(model, "written,", len(run(model)["matrices"]), "matrices")
    elif cmd == "read":
        print(json.dumps(read(), indent=1))
    else:
        raise SystemExit(f"unknown command {cmd!r}")
