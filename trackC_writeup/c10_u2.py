"""
trackC_writeup/c10_u2.py — C10 U2 (`trackC_writeup/design-C10.md` "U2"; Blocked 231 (a), (d) as
recommended, the user to confirm): description on U1's stored per-head E2 records, no forward pass.

(a) the late reversal on the 31 released runs: r (first step after s* with m > 0.5), m(143000) with its
head-bootstrap interval ("above ½" iff wholly above 0.5), the share of heads above 0.5 at the end, the
heads that turned back, and per-layer medians beside.
(d) the flat arms against their ramped twins (same init, same order): per shared step the median of the
per-head difference E2_flat − E2_ramp with a paired head-bootstrap interval; a step separates iff it
excludes 0. Known answers K1 (step 0 identical) and K2 (a planted +0.1 step) refuse.

    METS_DATA=<main>/data python -m trackC_writeup.c10_u2 read

Tier 1, description (nothing here is registered).
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from trackC_writeup import c10_u1 as u1

OUT = u1.DATA / "trackC" / "c10" / "2026-12-10-u2"
END = 143000
RELEASED = [r for r, c in u1.RUNS.items() if c["family"].endswith("released") or c["family"] == "70m long ramp"]
PAIRS = (("F", "A0"), ("Fp", "A0p"), ("Fh", "A0"), ("Ft", "A0"))
# added after /challenge-pr on #479 (finding 3), post hoc: pairs that differ only in data order (same init,
# same schedule), so the rule's separations there are the harness's noise; a step is read beyond it only if
# its |median Δ| exceeds the largest |median Δ| on these pairs
ORDER_PAIRS = (("A0p", "A0"), ("Fp", "F"))
PLANT = 0.1


class C10U2Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def rng_for(part: int, run: str) -> np.random.Generator:
    return np.random.default_rng([u1.SEED, 2, part, u1.RUN_INDEX[run]])


# ---------------------------------------------------------------- (a)

def reversal(E: np.ndarray, grid: Sequence[int], rng, n_layers: Optional[int] = None) -> dict:
    """E (heads, steps) on the 18-step grid, heads in layer-major order."""
    grid = list(grid)
    if grid[-1] != END:
        raise C10U2Refused(f"grid ends at {grid[-1]}, not {END}")
    m = np.median(E, axis=0)
    i = int(np.argmin(m))
    after = [j for j in range(i + 1, len(grid)) if m[j] > 0.5]
    end = E[:, -1]
    ci = u1.boot_median_ci(end, rng)
    dip = E[:, i] < 0.5
    up = end > 0.5
    # added after /challenge-pr on #479 (finding 1): whether dipping predicts ending above ½
    out = {"s_star": int(grid[i]), "m_min": float(m[i]), "r": int(grid[after[0]]) if after else None,
           "m_end": float(m[-1]), "m_end_ci": ci, "above_half": bool(ci[0] > 0.5),
           "below_half": bool(ci[1] < 0.5),                 # finding 2: three-way, ½ is the init's level
           "share_dip": float(dip.mean()),
           "p_up_given_dip": float(up[dip].mean()) if dip.any() else None,
           "p_up_given_no_dip": float(up[~dip].mean()) if (~dip).any() else None,
           "share_end": float(up.mean()),
           "turned_back": float((dip & up).sum() / dip.sum()) if dip.any() else None,
           "from_dip": float((dip & up).sum() / up.sum()) if up.any() else None,
           "n_heads": int(E.shape[0])}
    if n_layers:
        H = E.shape[0] // n_layers
        out["layer_median_s_star"] = [float(np.median(E[l * H:(l + 1) * H, i])) for l in range(n_layers)]
        out["layer_median_end"] = [float(np.median(E[l * H:(l + 1) * H, -1])) for l in range(n_layers)]
    return out


# ---------------------------------------------------------------- (d)

def paired(Ef: np.ndarray, Er: np.ndarray, grid: Sequence[int], rng, n: int = u1.N_BOOT) -> dict:
    """Ef, Er (heads, steps) on the same shared grid, the same heads. Per step: median Δ and its
    paired head-bootstrap 95 % interval (one resample of heads for both arms)."""
    if Ef.shape != Er.shape or Ef.shape[1] != len(grid):
        raise C10U2Refused(f"shapes {Ef.shape}, {Er.shape}, grid {len(grid)}")
    D = Ef - Er
    idx = rng.integers(0, D.shape[0], size=(n, D.shape[0]))
    meds = np.median(D[idx], axis=1)                        # (n, steps)
    lo, hi = np.quantile(meds, 0.025, axis=0), np.quantile(meds, 0.975, axis=0)
    med = np.median(D, axis=0)
    sep = [("above" if lo[j] > 0 else "below" if hi[j] < 0 else None) for j in range(len(grid))]
    first_above = next((int(grid[j]) for j in range(len(grid)) if sep[j] == "above"), None)
    mf, mr = np.median(Ef, axis=0), np.median(Er, axis=0)
    return {"grid": [int(g) for g in grid], "median_delta": [float(v) for v in med],
            "ci": [[float(a), float(b)] for a, b in zip(lo, hi)], "separates": sep,
            "steps_above": [int(g) for g, s in zip(grid, sep) if s == "above"],
            "steps_below": [int(g) for g, s in zip(grid, sep) if s == "below"],
            "first_above": first_above,
            "m_flat": [float(v) for v in mf], "m_ramp": [float(v) for v in mr],
            "flat_max": float(mf.max()), "flat_max_step": int(grid[int(np.argmax(mf))]),
            "ramp_min": float(mr.min()), "ramp_min_step": int(grid[int(np.argmin(mr))]),
            # the design asks for each arm's max m and its step (CodeRabbit on #479)
            "ramp_max": float(mr.max()), "ramp_max_step": int(grid[int(np.argmax(mr))])}


def shared(flat: str, ramp: str):
    gf, gr = list(u1.RUNS[flat]["grid"]), list(u1.RUNS[ramp]["grid"])
    g = [s for s in gf if s in set(gr)]
    Ef, Er = u1.load_e2(flat), u1.load_e2(ramp)
    return Ef[:, [gf.index(s) for s in g]], Er[:, [gr.index(s) for s in g]], g


def known(seed_rng=None) -> dict:
    """K1 on every pair's step 0; K2 on A0 against itself (+0.1 at one planted step)."""
    k1 = {}
    for f, r in PAIRS:
        Ef, Er, g = shared(f, r)
        if g[0] != 0:
            raise C10U2Refused(f"{f}/{r}: shared grid starts at {g[0]}")
        k1[f"{f}/{r}"] = float(np.abs(Ef[:, 0] - Er[:, 0]).max())
        if k1[f"{f}/{r}"] != 0.0:
            raise C10U2Refused(f"K1: {f}/{r} differ at step 0 by {k1[f'{f}/{r}']}")
    E = u1.load_e2("A0")
    g = list(u1.RUNS["A0"]["grid"])
    rng = seed_rng or np.random.default_rng([u1.SEED, 2, 99])
    self_ = paired(E, E, g, rng)
    if any(s is not None for s in self_["separates"]):
        raise C10U2Refused("K2: A0 against itself separates")
    j = g.index(1000)
    P = E.copy()
    P[:, j] += PLANT
    pl = paired(P, E, g, rng)
    if pl["steps_above"] != [1000] or pl["steps_below"]:
        raise C10U2Refused(f"K2: the planted step reads {pl['steps_above']} above, {pl['steps_below']} below")
    return {"K1_max_abs_step0": k1, "K2_self_separated": 0, "K2_planted_at": 1000, "K2_planted_reads": pl["steps_above"],
            "pass": True}


def read(out: Path = OUT) -> dict:
    from core.records import write_record
    kn = known()
    a = {}
    for run in RELEASED:
        E = u1.load_e2(run)
        nl = {"70m": 6, "160m": 12, "410m": 24}[run.split("-")[1]]
        a[run] = {"family": u1.RUNS[run]["family"], **reversal(E, u1.RUNS[run]["grid"], rng_for(1, run), nl)}
    fam = {}
    for run, x in a.items():
        f = fam.setdefault(x["family"], {"runs": 0, "above_half": 0, "below_half": 0, "r": [], "m_end": [],
                                          "share_end": [], "turned_back": [], "dip_less_likely_up": 0})
        f["runs"] += 1
        f["above_half"] += int(x["above_half"])
        f["below_half"] += int(x["below_half"])
        if x["p_up_given_no_dip"] is not None and x["p_up_given_dip"] is not None:
            f["dip_less_likely_up"] += int(x["p_up_given_dip"] < x["p_up_given_no_dip"])
        if x["r"] is not None:
            f["r"].append(x["r"])
        f["m_end"].append(x["m_end"])
        f["share_end"].append(x["share_end"])
        if x["turned_back"] is not None:
            f["turned_back"].append(x["turned_back"])
    for f in fam.values():
        for k in ("m_end", "share_end", "turned_back"):
            v = f.pop(k)
            f[f"{k}_range"] = [min(v), max(v)] if v else None
        f["r_values"] = sorted(set(f.pop("r")))
    d = {}
    for f, r in PAIRS:
        Ef, Er, g = shared(f, r)
        d[f"{f}/{r}"] = paired(Ef, Er, g, rng_for(4, f))
    order = {}
    for f, r in ORDER_PAIRS:
        Ef, Er, g = shared(f, r)
        order[f"{f}/{r}"] = paired(Ef, Er, g, rng_for(5, f))
    floor = max(abs(v) for x in order.values() for v in x["median_delta"])
    for x in d.values():
        x["beyond_order_floor"] = [g for g, v, sp in zip(x["grid"], x["median_delta"], x["separates"])
                                   if sp is not None and abs(v) > floor]
    res = {"code": code_sha(), "design": "trackC_writeup/design-C10.md 'U2'", "e2_dir": str(u1.OUT / "e2"),
           "known": kn, "a_runs": a, "a_families": fam, "d_pairs": d,
           "d_order_only": order, "d_order_floor": floor,
           # the always-present values the writer checks are populated (r, turned back, first_above may be None)
           "a_m_end": [a[r]["m_end"] for r in RELEASED],
           "d_median_delta": [v for x in d.values() for v in x["median_delta"]]}
    out.mkdir(parents=True, exist_ok=True)
    write_record(out / "read.json", res, require=["a_m_end", "d_median_delta"])
    for name, f in fam.items():
        print(f"(a) {name}: {f['above_half']} above / {f['below_half']} below ½ of {f['runs']} at {END}; "
              f"dip less likely up on {f['dip_less_likely_up']}; r {f['r_values']}; "
              f"m_end {f['m_end_range']}; share_end {f['share_end_range']}; turned back {f['turned_back_range']}")
    for k, x in d.items():
        print(f"(d) {k}: above at {x['steps_above']}; below at {x['steps_below']}; beyond the order floor "
              f"{floor:.3f} at {x['beyond_order_floor']}; flat max {x['flat_max']:.3f} "
              f"at {x['flat_max_step']}; ramp min {x['ramp_min']:.3f} at {x['ramp_min_step']}")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=("read", "known"))
    a = ap.parse_args(argv)
    if a.cmd == "known":
        print(known())
    else:
        read()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
