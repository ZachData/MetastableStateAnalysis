"""C5 M1n, post hoc, beside the read (`/challenge-pr`/CodeRabbit on #482: "the calibration gate does not cover the real design size or frame"):
the planted null and the planted effect through C5 M1n's pipeline **on token-centred clouds at the real size** (n = 465 and 240, d = 1024, β 3.5),
7 draws pooled as the read pools 7 prompts, with a detection curve (a cluster strength at 0 / 0.25 / 0.5 / 1.0 of the original).
Same moments, null (common random numbers, R = 6), surrogate and `excess` as C5 M1n; nothing in C5 M1n moves.  Tier 1, description.

    python -m trackC_writeup.c5_m1n_cal --out <dir>        # GPU
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from core.records import write_record
from trackC_writeup import c2_aniso
from trackC_writeup import c5_m1n as m1n
from trackC_writeup.c5_m1x import moments

BETA = 3.5
D = 1024
SIZES = (465, 240)
DOSES = (0.0, 0.25, 0.5, 1.0)
N_DRAWS = 7


def clusters_series(seed: int, n: int, d: int, dose: float, T: int = 25) -> list:
    """C5 M1n's 'clusters' with the weight's swing scaled by ``dose`` (dose 1 is M1n's planted effect; dose 0 holds the weight fixed)."""
    rng = np.random.default_rng(seed)
    centres = np.linalg.qr(rng.normal(size=(d, 4)))[0].T
    z = rng.normal(size=(n, d))
    a = rng.integers(0, 4, n)
    out = []
    for t in range(T):
        w = 2.0 + dose * 1.5 * np.sin(1.3 * t)
        X = w * centres[a] + z / np.sqrt(d)
        out.append(X / np.linalg.norm(X, axis=1, keepdims=True))
    return out


def case(make, device: str) -> dict:
    real, surr = [], []
    for p in range(N_DRAWS):
        cl = [c2_aniso.centred(U) for U in make(p)]
        mc = np.array([moments(U @ U.T) for U in cl])
        ns = m1n.null_and_surrogate(cl, seed=p, device=device, betas=(BETA,))
        real += m1n.drop_stats(mc, ns["mn"], BETA)
        surr += ns["surr"][str(BETA)]
    ex = m1n.excess(m1n.cell_of(real), m1n.cell_of(surr))
    ex["label"] = m1n.label(ex)
    return ex


def main(a) -> int:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = {"baseline_200x64_uncentred": m1n.calibrate(device=device), "cases": {}}
    for n in SIZES:
        res["cases"][f"gauss_n{n}"] = case(lambda p, n=n: m1n.planted_series("gauss", seed=p, n=n, d=D), device)
        for dose in DOSES:
            res["cases"][f"clusters_dose{dose}_n{n}"] = case(lambda p, n=n, dose=dose: clusters_series(p, n, D, dose), device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_record(out / "results.json", res, require=["cases"])
    for k, v in res["cases"].items():
        print(k, "thin %d" % v["drops_real"] if v["thin"] else {kk: round(x, 3) for kk, x in v.items() if kk in ("E_D", "D", "D_surrogate", "drops_real", "drops_surrogate")}, v.get("label"))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    raise SystemExit(main(ap.parse_args()))
