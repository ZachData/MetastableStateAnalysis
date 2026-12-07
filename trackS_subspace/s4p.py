"""
trackS_subspace/s4p.py — S4′'s per-transition instrument (`trackS_subspace/design-S4p.md`, proposed;
its freeze is Blocked 224, the user's). Built before the freeze as U1's harness: it trains nothing.

Q1′'s instrument (D1 (a)): per transition t of a depth-L toy, the drop rate D_t(s), the share of
units (item, t) whose uncentred E₁ falls by more than REL_TOL relative across t at step s. A cell
(arm, seed, t, s) is **gated** iff (1) open: ≥ 20 units not already dropping; (2) seen: plant B
(`s4.b_units`, token-independent spread on the later state) at some dose ≤ 1 turns ≥ 0.4 of the
open units; (3) null: D_t ≤ 0.05 on the 3 fresh inits (pooled). Dates on the grid: m₃ the running
median of 3, P = max m₃; rise = first grid step with m₃ ≥ P/2 ("no rise" if P < 0.1 or the rise
is the first grid step); fall = first grid step after argmax m₃ with m₃ < P/2. A rise is read
only if the cell one grid step before it is gated; a fall only if its own cell is gated.

U1's go / no-go (design "Units and budget", #465 finding 4): the gate's **dry run on R2** at every
grid step of S4's toy grid. Post hoc (R2's V was read in S4): its dates are not findings. Go iff
R2's transition-1 rise is read.

    HF_HOME=<HDD_1TB>/mets_data/hf HF_HUB_OFFLINE=1 python -m trackS_subspace.s4p dryrun --out <dir>

Tier 1, description (nothing here is registered).
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from trackA_force.a5_seeds import REL_TOL
from trackS_subspace import s4

# placed in design-S4p.md "The per-transition gate" (2026-12-05, before any toy was trained)
OPEN_MIN = 20                     # (1) open: units not already dropping
SEEN_SHARE = 0.4                  # (2) seen: plant B turns this share of the open units
DOSES = s4.U2_DOSES               # 0.01 … 1 (S4 U2), ceiling 1
DOSE_MAX = 1.0                    # placed: S4 U2's ceiling (design-S4p.md)
NULL_MAX = 0.05                   # placed: (3) null, D_t on the fresh inits (design-S4p.md)
P_MIN = 0.1                       # placed: "no rise" below this peak (design-S4p.md)
N_INIT = 3
DRY_ARM = "R2"
R2_UNSAVED = (0,)                 # the L-series saves no step-0 checkpoint (S4's grid starts at 1)


class S4pRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackS_subspace/s4p.py",):
        h.update((Path(s4.REPO) / f).read_bytes())
    return h.hexdigest()[:12] + "+" + s4.code_sha()


# ---------------------------------------------------------------- the rule (pure)

def drop_rate(drops: Sequence[float], tol: float = REL_TOL) -> float:
    d = np.asarray(drops, float)
    if d.size == 0:
        raise S4pRefused("no units")
    return float(np.mean(d > tol))


def gate_cell(base: Sequence[float], planted: Dict[float, Sequence[float]], null_rate: float,
              tol: float = REL_TOL) -> dict:
    """One cell's gate. ``base``: each unit's relative drop; ``planted``: dose → each unit's drop
    with plant B at that dose (same unit order); ``null_rate``: D_t on the fresh inits."""
    b = np.asarray(base, float)
    is_open = b <= tol
    n_open = int(is_open.sum())
    turned = {}
    for x, v in sorted(planted.items()):
        v = np.asarray(v, float)
        if v.shape != b.shape:
            raise S4pRefused(f"dose {x}: {v.shape} units against {b.shape}")
        turned[x] = float(np.mean(v[is_open] > tol)) if n_open else 0.0
    seen = [x for x, s in turned.items() if 0 < x <= DOSE_MAX and s >= SEEN_SHARE]
    c1, c2, c3 = n_open >= OPEN_MIN, bool(seen), null_rate <= NULL_MAX
    fails = [n for n, ok in (("open", c1), ("seen", c2), ("null", c3)) if not ok]
    return {"rate": float(np.mean(b > tol)), "units": int(b.size), "open": n_open,
            "turned": {f"{x:g}": s for x, s in turned.items()}, "dose_seen": min(seen) if seen else None,
            "null_rate": float(null_rate), "gated": not fails, "fails": fails}


def date_read(rates: Sequence[float], grid: Sequence[int], gated: Sequence[bool]) -> dict:
    """The rise and fall of one (arm, seed, transition) series on its grid, each read or refused."""
    if not (len(rates) == len(grid) == len(gated)) or not len(grid):
        raise S4pRefused(f"series of {len(rates)} rates, {len(grid)} steps, {len(gated)} gates")
    m = s4.med3(rates)
    P = float(m.max())
    out = {"peak": P, "peak_step": int(grid[int(np.argmax(m))]), "m3": [float(x) for x in m]}
    k = int(np.argmax(m))
    i = int(np.argmax(m >= P / 2)) if P > 0 else 0
    if P < P_MIN or i == 0:
        out["rise"] = {"step": None, "status": "no rise",
                       "why": f"peak {P:.3g} < {P_MIN}" if P < P_MIN else "the rise is the first grid step"}
    else:
        ok = bool(gated[i - 1])
        out["rise"] = {"step": int(grid[i]), "index": i, "gated_at": int(grid[i - 1]),
                       "status": "read" if ok else "refused by its gate"}
    after = [j for j in range(k + 1, len(m)) if m[j] < P / 2]
    if P < P_MIN or not after:
        out["fall"] = {"step": None, "status": "no fall"}
    else:
        j = after[0]
        ok = bool(gated[j])
        out["fall"] = {"step": int(grid[j]), "index": j, "gated_at": int(grid[j]),
                       "status": "read" if ok else "refused by its gate"}
    return out


def unit_drops(hs: Sequence[np.ndarray], rng: np.random.Generator) -> dict:
    """One item's states → per transition: the base drop and plant B's drop per dose."""
    from trackC_writeup import c2_seeds as cs
    base = cs._drops(hs)["u"]
    b = s4.b_units(hs, DOSES, rng)
    return {"base": base, "planted": {f"{x:g}": b["plants"][f"{x:g}"] for x in DOSES}, "move": b["move"]}


def cell_from_units(units: Dict[str, dict], t: int, null_rate: float) -> dict:
    items = sorted(units)
    base = [units[p]["base"][t] for p in items]
    planted = {x: [units[p]["planted"][f"{x:g}"][t] for p in items] for x in DOSES}
    out = gate_cell(base, planted, null_rate)
    # beside (#466 finding 5): the layer's own displacement, plant B's dose unit, so a read date's
    # smallest seen dose can be set against how far the layer actually moves the tokens
    out["move_median"] = float(np.median([units[p]["move"][t] for p in items]))
    return out


# ---------------------------------------------------------------- the dry run on R2

def _items(r: "s4.Reader", texts: Dict[str, str]) -> List[str]:
    return [p for p in texts if s4.top_share(r.ids[p]) <= s4.SHARE_BAR and len(r.ids[p]) <= s4.TOY_CTX]


def _units_at(r: "s4.Reader", step: Optional[int], init_seed: Optional[int], seed_key: int) -> Dict[str, dict]:
    st, _, _ = r.states_at(step, init_seed=init_seed)
    rng = np.random.default_rng([s4.GATE_SEED, seed_key])
    out = {}
    for p in sorted(r.texts):
        hs = st[p][0]
        if not all(np.isfinite(h).all() for h in hs):
            raise S4pRefused(f"step {step} init {init_seed} {p}: a non-finite state")
        out[p] = unit_drops(hs, rng)
    return out


def dryrun(a) -> int:
    from core.records import write_record
    torch, device = s4._dev()
    arm = DRY_ARM
    out = Path(a.out) / arm
    out.mkdir(parents=True, exist_ok=True)
    texts, lhash = s4.library_texts()
    r = s4.Reader(arm, texts, device, True)
    items = _items(r, texts)
    r.texts = {p: texts[p] for p in items}
    L = s4.n_layers(arm)
    if a.grid == "full":                 # the design's grid steps: the run's own checkpoint grid (#466 finding 3)
        from trackS_subspace.s4p_train import ckpt_grid
        grid = [x for x in ckpt_grid(75000) if x not in R2_UNSAVED]
    else:
        grid = list(s4.grid(arm))        # S4's thinned toy grid (the first dry run's; beside)
    if a.limit:
        grid = grid[:a.limit]
    null_units = [_units_at(r, None, k, 10_000 + k) for k in range(N_INIT)]
    null_rate = [drop_rate([u[p]["base"][t] for u in null_units for p in items]) for t in range(L)]
    null_each = [[drop_rate([u[p]["base"][t] for p in items]) for u in null_units] for t in range(L)]
    rule = {"open_min": OPEN_MIN, "seen_share": SEEN_SHARE, "doses": list(DOSES), "dose_max": DOSE_MAX,
            "null_max": NULL_MAX, "p_min": P_MIN, "n_init": N_INIT}
    key = {"code": code_sha(), "rule": rule, "null_rate": null_rate, "items": items, "library_hash": lhash}
    cells: Dict[int, List[dict]] = {}
    k, n = (int(x) for x in a.part.split("/"))
    for i, s in enumerate(grid):
        f = out / "dry_steps" / f"step{s}.json"
        if i % n != k and not f.exists():
            continue                     # another part's step, not written yet
        if f.exists():                   # reused only if written by this code, rule, null and items (#466 finding 2)
            import json
            old = json.loads(f.read_text())
            bad = [k for k in key if old.get(k) != key[k]]
            if bad:
                raise S4pRefused(f"{f} was written under another {bad}: use a fresh --out")
            cells[s] = old["cells"]
            continue
        u = _units_at(r, s, None, s)
        cells[s] = [cell_from_units(u, t, null_rate[t]) for t in range(L)]
        write_record(f, {"step": s, "rates": [c["rate"] for c in cells[s]], "cells": cells[s], **key},
                     require=["rates"],
                     allow_constant={"rates": "one value per transition; two may be equal"})
        print(f"step {s}: " + "; ".join(f"t{t} D {c['rate']:.2f} open {c['open']} seen {c['dose_seen']} "
                                        f"{'gated' if c['gated'] else 'refused ' + ','.join(c['fails'])}"
                                        for t, c in enumerate(cells[s])), flush=True)
    if len(cells) < len(grid):
        print(f"part {a.part}: {len(cells)} of {len(grid)} steps here; re-run with --part 0/1 to read")
        return 0
    reading = {}
    for t in range(L):
        reading[t] = date_read([cells[s][t]["rate"] for s in grid], grid, [cells[s][t]["gated"] for s in grid])
        reading[t]["gated_steps"] = [s for s in grid if cells[s][t]["gated"]]
        reading[t]["fails_by_condition"] = {c: sum(c in cells[s][t]["fails"] for s in grid)
                                            for c in ("open", "seen", "null")}
    for t in range(L):
        for kind in ("rise", "fall"):
            d = reading[t][kind]
            if d.get("gated_at") is not None:
                c = cells[d["gated_at"]][t]
                d["dose_seen"], d["move_median"] = c["dose_seen"], c["move_median"]
    go = reading[1]["rise"]["status"] == "read"
    res = {"code": code_sha(), "design": "trackS_subspace/design-S4p.md 'Units and budget' U1 (dry run)",
           "post_hoc": "R2's V was read in S4 (U1b, U2): these dates are not findings",
           "arm": arm, "library_hash": lhash, "items": items, "n_items": len(items),
           "beside_items": [p for p in texts if p not in items], "grid": grid, "grid_kind": a.grid,
           "rel_tol": REL_TOL, "rule": rule,
           "seen_at_dose1_when_open": {str(t): [cells[s][t]["turned"]["1"] for s in grid if cells[s][t]["open"]]
                                       for t in range(L)},
           "null_rate": null_rate, "null_rate_each_init": null_each,
           "series": {str(t): [cells[s][t]["rate"] for s in grid] for t in range(L)},
           "reading": {str(t): v for t, v in reading.items()}, "go": go,
           "meta": {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                    "torch": torch.__version__, "dtype": "float32"}}
    write_record(out / ("dryrun.json" if not a.limit else f"dryrun_limit{a.limit}.json"), res,
                 require=["series", "null_rate"],
                 allow_constant={"null_rate": "one value per transition; the inits' rates may all be 0",
                                 **({"series": "a QUICK slice of the first grid steps"} if a.limit else {})})
    for t in range(L):
        x = reading[t]
        print(f"t{t}: peak {x['peak']:.2f} at {x['peak_step']}; rise {x['rise']}; fall {x['fall']}; "
              f"gated {len(x['gated_steps'])} of {len(grid)}; fails {x['fails_by_condition']}")
    print("null", [round(v, 3) for v in null_rate], "GO" if go else "NO-GO")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=("dryrun",))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N grid steps only (a QUICK slice)")
    ap.add_argument("--grid", choices=("full", "toy"), default="full")
    ap.add_argument("--part", default="0/1", help="k/n: compute every n-th missing step from k (parallel runs)")
    a = ap.parse_args(argv)
    return {"dryrun": dryrun}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
