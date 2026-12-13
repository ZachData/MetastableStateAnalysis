"""C5 M1u, beside (post hoc, from the record on disk; no forward pass): gap and count apart, and the prompts.

U2 and U3 of `design-C5m1u.md` were read pair by pair and are confounded (frequent tokens sit farther apart). Here: the partial Spearman correlation
of a pair's last-state cosine with log gap given log count, and with log count given log gap; and the same per prompt (the 7 prompts' pair counts differ by orders of magnitude).
Seed 0 only (the three seeds read the same pairs). Post hoc: nothing was frozen for it.

    python -m trackC_writeup.c5_m1u_beside --out <c5m1u dir> [--json <path>]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from core.records import write_record
from trackA_force.a1a import V1
from trackC_writeup import c5_m1u as u


def partial_spearman(x, y, z) -> float:
    """Spearman correlation of x and y with the (rank-)linear effect of z removed from both."""
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    def resid(a, b):
        b = b - b.mean()
        return a - a.mean() - b * (b @ (a - a.mean())) / (b @ b)
    ex, ey = resid(rx, rz), resid(ry, rz)
    return float(ex @ ey / np.sqrt((ex @ ex) * (ey @ ey)))


def read(out: Path) -> dict:
    M = u.load(out)
    res = {"per_cell": {}, "per_prompt_pairs": {p: int(len(M[(0, 512, p)]["i"])) for p in V1}}
    for fr in u.FRAMES:
        for s in u.STEPS:
            fin = np.concatenate([np.asarray(M[(0, s, p)]["G_" + fr])[-1] for p in V1])
            gap = np.concatenate([np.asarray(M[(0, s, p)]["j"]) - np.asarray(M[(0, s, p)]["i"]) for p in V1]).astype(float)
            cnt = np.concatenate([np.asarray(M[(0, s, p)]["count"]) for p in V1]).astype(float)
            lg, lc = np.log(gap), np.log(cnt)
            cell = {"rho_gap": float(spearmanr(lg, fin)[0]), "rho_count": float(spearmanr(lc, fin)[0]), "rho_gap_count": float(spearmanr(lg, lc)[0]),
                    "partial_gap_given_count": partial_spearman(lg, fin, lc), "partial_count_given_gap": partial_spearman(lc, fin, lg), "per_prompt": {}}
            for p in V1:
                G = np.asarray(M[(0, s, p)]["G_" + fr])[-1]
                g = np.log((np.asarray(M[(0, s, p)]["j"]) - np.asarray(M[(0, s, p)]["i"])).astype(float))
                c = np.log(np.asarray(M[(0, s, p)]["count"]).astype(float))
                cell["per_prompt"][p] = {"pairs": int(len(G)), "median_final": float(np.median(G)),
                                         "rho_gap": u.spearman(g, G), "rho_count": u.spearman(c, G)}
            res["per_cell"][f"{fr}_step{s}"] = cell
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    r = read(Path(a.out))
    if a.json:
        write_record(Path(a.json), r, require=["per_cell"], allow_constant={"per_cell": "the keys are cells; constants (the gap-count correlation 0.125) are real"})
    print("pairs per prompt", r["per_prompt_pairs"])
    for k, c in r["per_cell"].items():
        print(k, {x: round(c[x], 3) for x in ("rho_gap", "rho_count", "rho_gap_count", "partial_gap_given_count", "partial_count_given_gap")})
    for k in ("cen_step1000", "cen_step4000"):
        for p, c in r["per_cell"][k]["per_prompt"].items():
            print(" ", k, p, c["pairs"], "median final", round(c["median_final"], 3), "rho gap", None if np.isnan(c["rho_gap"]) else round(c["rho_gap"], 3), "rho count", None if np.isnan(c["rho_count"]) else round(c["rho_count"], 3))
