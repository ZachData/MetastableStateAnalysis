"""C10 U2r: Blocked 231's residuals (b) L3 under a paired readability rule, with a planted-null check of the rule;
(e) F½'s dip at 384 (`design-C10.md` "U2r"; description, post hoc).

    METS_DATA=<main>/data python -m trackC_writeup.c10_u2r read      # CPU, seconds

Tier 1, nothing registered; U1's and U2's labels are not moved.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Dict, Sequence

import numpy as np

from core.records import write_record
from trackC_writeup import c10_u1 as u1

OUT = u1.DATA / "trackC" / "c10" / "2026-12-20-u2r"
SEED = 20261220
N_NULL = 1000
NULL_MAX = 0.05            # placed (design: a rule read "readable" on > 5 % of planted nulls is not usable there)
OFFSET_SD = 0.05           # placed (design: each null head's persistent offset)
EARLY_MAX = 64             # the steps whose within-head SD sets the null's step noise (design)
L3_RUNS = u1.SEEDS70 + ["pythia-70m-warmup01", "A0", "F", "A0p", "Fp"]


class U2rRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((u1.REPO / "trackC_writeup/c10_u2r.py").read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- pure


def paired_date(E: np.ndarray, rng, n: int = u1.N_BOOT) -> dict:
    """E (heads, steps), grid from 0. s* = the first minimum of the median (U1's); the paired head-bootstrap interval
    of median_h(E_h(s*) − E_h(0)); readable iff it lies wholly below 0."""
    m = np.median(E, axis=0)
    i = int(np.argmin(m))
    d = E[:, i] - E[:, 0]
    idx = rng.integers(0, E.shape[0], size=(n, E.shape[0]))
    meds = np.median(d[idx], axis=1)
    lo, hi = float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))
    return {"i": i, "median_delta": float(np.median(d)), "ci": [lo, hi], "readable": bool(hi < 0)}


def null_series(n_heads: int, n_steps: int, step_sd: float, rng) -> np.ndarray:
    """A planted null: per head a persistent offset N(0.5, OFFSET_SD), plus independent step noise N(0, step_sd);
    clipped to [0, 1]; no dip."""
    off = rng.normal(0.5, OFFSET_SD, size=(n_heads, 1))
    return np.clip(off + rng.normal(0.0, step_sd, size=(n_heads, n_steps)), 0.0, 1.0)


def within_sd(E: np.ndarray, grid: Sequence[int]) -> float:
    """The median over heads of each head's SD over the grid's steps ≤ EARLY_MAX (the flat start)."""
    j = [k for k, s in enumerate(grid) if s <= EARLY_MAX]
    if len(j) < 3:
        raise U2rRefused(f"only {len(j)} steps ≤ {EARLY_MAX}")
    return float(np.median(np.std(E[:, j], axis=1, ddof=1)))


def null_rate(n_heads: int, n_steps: int, step_sd: float, seed, n_null: int = N_NULL, n_boot: int = 1000) -> float:
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_null):
        hits += paired_date(null_series(n_heads, n_steps, step_sd, rng), rng, n_boot)["readable"]
    return hits / n_null


def l3(rows: Dict[str, dict], usable: Dict[str, bool]) -> dict:
    """U1's L3 with the paired rule; a run whose grid failed the null reads "unread (rule fails its null)"."""
    s = {r: rows[r]["s_star"] for r in L3_RUNS}
    bad_null = [r for r in L3_RUNS if not usable[r]]
    unread = [r for r in L3_RUNS if usable[r] and not rows[r]["readable_paired"]]
    i_ok = all(s["pythia-70m-warmup01"] > s[r] for r in u1.SEEDS70)
    ii_ok = s["F"] < s["A0"] and s["Fp"] < s["A0p"]
    if bad_null:
        lab = "unread (rule fails its null)"
    elif unread:
        lab = "unread"
    elif i_ok and ii_ok:
        lab = "holds"
    else:
        lab = "fails: " + ", ".join(n for n, ok in (("(i)", i_ok), ("(ii)", ii_ok)) if not ok)
    return {"label": lab, "rule_fails_null": bad_null, "unreadable_paired": unread, "s_star": s,
            "i_warmup01_later_than_every_seed": i_ok, "ii_flat_earlier_than_harness": ii_ok}


# ---------------------------------------------------------------- the read


def read(out: Path = OUT) -> dict:
    rows, usable, nulls = {}, {}, {}
    sd_by_grid: Dict[tuple, list] = {}
    E_of = {r: u1.load_e2(r) for r in L3_RUNS + ["Fh"]}
    for r in L3_RUNS:
        sd_by_grid.setdefault(tuple(u1.RUNS[r]["grid"]), []).append(within_sd(E_of[r], u1.RUNS[r]["grid"]))
    for gi, (grid, sds) in enumerate(sd_by_grid.items()):
        sd = float(np.median(sds))
        n_heads = E_of[next(r for r in L3_RUNS if tuple(u1.RUNS[r]["grid"]) == grid)].shape[0]
        rate = null_rate(n_heads, len(grid), sd, [SEED, 0, gi])
        nulls[str(len(grid))] = {"n_steps": len(grid), "n_heads": n_heads, "step_sd": sd, "null_readable_rate": rate,
                                 "usable": bool(rate <= NULL_MAX)}
    for r in L3_RUNS:
        g = u1.RUNS[r]["grid"]
        pd = paired_date(E_of[r], np.random.default_rng([SEED, 1, u1.RUN_INDEX[r]]))
        rows[r] = {"s_star": int(g[pd["i"]]), "median_delta": pd["median_delta"], "ci_paired": pd["ci"],
                   "readable_paired": pd["readable"], "grid_steps": len(g)}
        usable[r] = nulls[str(len(g))]["usable"]
    # (e) F½'s dip
    gh = list(u1.RUNS["Fh"]["grid"])
    Eh = E_of["Fh"]
    rng = np.random.default_rng([SEED, 2, u1.RUN_INDEX["Fh"]])
    e = {}
    for s in (352, 384):
        j = gh.index(s)
        d = Eh[:, j] - Eh[:, 0]
        idx = rng.integers(0, d.size, size=(u1.N_BOOT, d.size))
        meds = np.median(d[idx], axis=1)
        e[str(s)] = {"median": float(np.median(Eh[:, j])), "median_delta_from_0": float(np.median(d)),
                     "ci": [float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))]}
    n_layers = 6
    per = Eh.reshape(n_layers, -1, Eh.shape[1])                       # heads are layer-major (U1's head_e2)
    ga = list(u1.RUNS["A0"]["grid"])
    Ea = u1.load_e2("A0").reshape(n_layers, -1, len(ga))
    e["per_layer"] = {"Fh_0": np.median(per[:, :, 0], axis=1).tolist(),
                      "Fh_384": np.median(per[:, :, gh.index(384)], axis=1).tolist(),
                      "A0_384": np.median(Ea[:, :, ga.index(384)], axis=1).tolist(),
                      "A0_1000": np.median(Ea[:, :, ga.index(1000)], axis=1).tolist()}
    Ea_flat = Ea.reshape(-1, len(ga))
    d = Eh[:, gh.index(384)] - Ea_flat[:, ga.index(384)]
    idx = rng.integers(0, d.size, size=(u1.N_BOOT, d.size))
    meds = np.median(d[idx], axis=1)
    e["Fh_minus_A0_at_384"] = {"median": float(np.median(d)),
                               "ci": [float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))]}
    e["A0_median_384_1000"] = [float(np.median(Ea_flat[:, ga.index(384)])), float(np.median(Ea_flat[:, ga.index(1000)]))]
    res = {"design": "trackC_writeup/design-C10.md U2r", "code": code_sha(), "seed": SEED, "n_null": N_NULL,
           "e2_code": "893b86238b7f", "nulls": nulls, "rows": rows, "L3_paired": l3(rows, usable), "e": e}
    write_record(out / "read.json", res, require=(("rows",), ("nulls",)))
    return res


def main(argv=None) -> int:
    import json
    args = sys.argv[1:] if argv is None else argv
    if args != ["read"]:
        raise SystemExit("usage: c10_u2r read")
    r = read()
    print(json.dumps({"nulls": r["nulls"], "L3_paired": r["L3_paired"], "e": {k: v for k, v in r["e"].items() if k != "per_layer"}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
