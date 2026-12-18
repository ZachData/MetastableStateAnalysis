"""
trackS_subspace/s4p_u3_q.py — S4′ U3's re-reads under the 12-17 amendments (`design-S4p.md` "Amended
2026-12-17", Blocked 234 (b), 235 (b), 236 (c), 244 (a)). CPU, from U2's records; no forward pass.
Written 2026-12-18 before any of its output.

1. ``floors``: induction's rise on every S4′ run under **both** floors (244 (a)): the amended
   2 × the fresh inits' largest head (the reading) and S4′'s frozen 0.1 (beside), both `s4.rise_fall`
   on the run's recorded prefix series. Q5′ ("never forms": on both Tt4 seeds no rise, or on both
   P_ind < 2 × init) read under each floor. Q2′'s precondition (every Hapax peak below every plain and
   random peak) beside, with and without the runs that 235 (b) calls unstable.
2. ``q2d``: Q2′ **as description** on the read rises (236 (c)). The frozen reading ("not asked" on
   every transition, `u2_read/q2.json`) stays the record. Stability is each arm's own objective
   (235 (b)): Hapax on its kept held-out targets (`u2_read/beside_heldout/*.all.json`,
   ``rise_before_20000.kept``), plain and the random mask on plain held-out loss (the run's
   ``stability``); an unstable run is left out. Per transition and arm pair, the rule's own
   comparison (`s4p_u2.separated`) on the rises that were read, two ways side by side: **missing**
   (a run with no rise drops out) and **censored** (no rise placed after every grid position, i.e.
   later than every read rise). A rise **refused by its gate** is missing both ways (it is not "no
   rise"). Each arm's per-seed positions and the paired per-seed differences are reported beside.

**Choices left open, fixed here before any output:** (1) a "rise" counts when its status is
``read``; "no rise" when the run's reading has no rise step and is not refused (status ``no rise``
or a None step without gate refusal); everything else (``refused``) is missing. (2) The censored
position is ``len(grid)`` (one past the last grid position). (3) An arm with no position left (the
missing way) gives no comparison for its pairs ("no rises to compare"). (4) The stability statistic
reuses the frozen 5 % bar before step 20,000.

    python -m trackS_subspace.s4p_u3_q floors --u2 <u2_read dir> --out <dir>
    python -m trackS_subspace.s4p_u3_q q2d --u2 <u2_read dir> --out <dir>

Tier 1, description (nothing registered).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from trackS_subspace import s4
from trackS_subspace import s4p_u2 as u2

FLOOR_OLD = 0.1
FLOOR_FACTOR = 2.0
STABLE_RISE = 0.05
RUNS = [u2.run_name("Tu4", loss, s) for loss in u2.LOSSES for s in u2.SEEDS_TU4] + \
       [u2.run_name("Tt4", "plain", s) for s in u2.SEEDS_TT4]


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- pure parts

def rise_under(v: Sequence[float], grid: Sequence[int], floor: float) -> dict:
    r = s4.rise_fall(v, grid)
    if r["peak"] < floor:
        r.update(rise=None, no_rise=True)
    return r


def rise_kind(rd: dict) -> str:
    """Choice 1: 'read', 'no rise' or 'missing' for one transition's rise record."""
    st = rd.get("status")
    if st == "read" and rd.get("step") is not None:
        return "read"
    if st and "refused" in str(st):
        return "missing"
    if rd.get("step") is None:
        return "no rise"
    return "missing"


def positions(kinds: Sequence[str], pos: Sequence[Optional[int]], n_grid: int, way: str) -> List[int]:
    """The arm's comparable positions under one way: 'missing' drops no-rise runs, 'censored' puts
    them at n_grid (after every grid position)."""
    out = []
    for k, p in zip(kinds, pos):
        if k == "read":
            out.append(int(p))
        elif k == "no rise" and way == "censored":
            out.append(int(n_grid))
    return out


def compare(x: Sequence[int], y: Sequence[int]) -> dict:
    if not x or not y:
        return {"compared": False, "why": "no rises to compare"}
    return {"compared": True, **u2.separated(x, y)}


# ---------------------------------------------------------------- inputs

def _series(u2_dir: Path, name: str):
    d = u2_dir / name
    r = json.loads((d / "reading.json").read_text())
    null = json.loads((d / "null.json").read_text())
    g = r["grid"]
    v = [json.loads((d / "steps" / f"step{s}.json").read_text())["probe"]["prefix_max"] for s in g]
    return r, null, g, v


def own_stable(u2_dir: Path, name: str, r: dict) -> dict:
    """235 (b): Hapax on kept held-out targets; plain and random on the run's plain held-out rule."""
    if "_hapax_" in name:
        b = json.loads((u2_dir / "beside_heldout" / f"{name}.all.json").read_text())["rise_before_20000"]["kept"]
        return {"stable": b["first_over_5pct"] is None, "statistic": b["max_rise"], "on": "kept targets"}
    return {"stable": not r["stability"]["unstable"], "statistic": None, "on": "plain held-out (the run's rule)"}


# ---------------------------------------------------------------- commands

def cmd_floors(a) -> int:
    from core.records import write_record
    u2_dir, out = Path(a.u2), Path(a.out)
    runs = {}
    for name in RUNS:
        r, null, g, v = _series(u2_dir, name)
        init = float(null["init_head_max"]["prefix"])
        row = {"init_head_max": init, "peak": None, "stable_own": own_stable(u2_dir, name, r)}
        for fl_name, fl in (("amended", FLOOR_FACTOR * init), ("frozen_0.1", FLOOR_OLD)):
            x = rise_under(v, g, fl)
            row["peak"], row["peak_step"] = x["peak"], x["peak_step"]
            row[fl_name] = {"floor": fl, "rise": x["rise"], "fall": x["fall"] if x["rise"] is not None else None}
        if r["induction"]["rise"] != row["frozen_0.1"]["rise"]:
            raise SystemExit(f"{name}: the 0.1 floor's rise {row['frozen_0.1']['rise']} differs from U2's "
                             f"{r['induction']['rise']}")
        runs[name] = row
    q5 = {}
    tt4 = [u2.run_name("Tt4", "plain", s) for s in u2.SEEDS_TT4]
    for fl_name in ("amended", "frozen_0.1"):
        nf = u2.q5_never_forms([runs[n][fl_name]["rise"] for n in tt4], [runs[n]["peak"] for n in tt4],
                               max(runs[n]["init_head_max"] for n in tt4))
        q5[fl_name] = nf
    pk = {loss: {s: runs[u2.run_name("Tu4", loss, s)] for s in u2.SEEDS_TU4} for loss in u2.LOSSES}
    pre_all = u2.q2_precondition({loss: [pk[loss][s]["peak"] for s in u2.SEEDS_TU4] for loss in u2.LOSSES})
    pre_st = u2.q2_precondition({loss: [pk[loss][s]["peak"] for s in u2.SEEDS_TU4 if pk[loss][s]["stable_own"]["stable"]]
                                 for loss in u2.LOSSES})
    res = {"code": code_sha(), "design": "trackS_subspace/design-S4p.md 'Amended 2026-12-17' (234 (b), 244 (a))",
           "runs": runs, "q5": q5, "q2_precondition": {"all_seeds": pre_all, "stable_on_own_objective": pre_st},
           "peaks": [runs[n]["peak"] for n in RUNS]}
    write_record(out / "floors.json", res, require=["peaks"])
    for n, x in runs.items():
        print(f"{n}: peak {x['peak']:.4f}; rise amended {x['amended']['rise']} (floor {x['amended']['floor']:.4f}), "
              f"0.1 {x['frozen_0.1']['rise']}; stable on own objective {x['stable_own']['stable']}")
    print("Q5′", json.dumps({k: v["never_forms"] for k, v in q5.items()}),
          "precondition", pre_all["holds"], pre_st["holds"])
    return 0


def cmd_q2d(a) -> int:
    from core.records import write_record
    u2_dir, out = Path(a.u2), Path(a.out)
    R = {loss: {s: json.loads((u2_dir / u2.run_name("Tu4", loss, s) / "reading.json").read_text())
                for s in u2.SEEDS_TU4} for loss in u2.LOSSES}
    stable = {loss: {s: own_stable(u2_dir, u2.run_name("Tu4", loss, s), R[loss][s]) for s in u2.SEEDS_TU4}
              for loss in u2.LOSSES}
    n_grid = len(R["plain"][0]["grid"])
    L = len(R["plain"][0]["reading"])
    trans = {}
    for tt in range(L):
        arms = {}
        for loss in u2.LOSSES:
            kinds, pos = [], []
            for s in u2.SEEDS_TU4:
                rd = R[loss][s]["reading"][str(tt)]["rise"]
                k = rise_kind(rd) if stable[loss][s]["stable"] else "missing"
                kinds.append(k)
                pos.append(rd.get("pos") if k == "read" else None)
            arms[loss] = {"kinds": kinds, "pos": pos,
                          "unstable_left_out": [s for s in u2.SEEDS_TU4 if not stable[loss][s]["stable"]]}
        ways = {}
        for way in ("missing", "censored"):
            P = {loss: positions(arms[loss]["kinds"], arms[loss]["pos"], n_grid, way) for loss in u2.LOSSES}
            ways[way] = {"positions": P,
                         "hapax_vs_plain": compare(P["hapax"], P["plain"]),
                         "hapax_vs_random": compare(P["hapax"], P["random"]),
                         "random_vs_plain": compare(P["random"], P["plain"])}
        paired = {}
        for a1, a2 in (("hapax", "plain"), ("hapax", "random"), ("random", "plain")):
            paired[f"{a1}_minus_{a2}"] = [
                None if arms[a1]["kinds"][i] != "read" or arms[a2]["kinds"][i] != "read"
                else int(arms[a1]["pos"][i]) - int(arms[a2]["pos"][i]) for i in range(len(u2.SEEDS_TU4))]
        trans[str(tt)] = {"arms": arms, "ways": ways, "paired_read_only": paired}
    frozen = json.loads((u2_dir / "q2.json").read_text())
    res = {"code": code_sha(), "design": "trackS_subspace/design-S4p.md 'Amended 2026-12-17' (236 (c), 235 (b))",
           "frozen_reading": frozen["reading"], "stability_own": {l: {str(s): v for s, v in d.items()} for l, d in stable.items()},
           "n_grid": n_grid, "transitions": trans, "n_transitions": L}
    write_record(out / "q2d.json", res, require=["n_grid", "n_transitions"])
    for tt, x in trans.items():
        line = [f"t{tt}"]
        for loss in u2.LOSSES:
            line.append(f"{loss} {x['arms'][loss]['kinds']}")
        for way, w in x["ways"].items():
            hp = w["hapax_vs_plain"]
            line.append(f"[{way}] H−P " + (f"{hp['side']} gap {hp['gap']} spread {hp['spread']} sep {hp['separated']}"
                                           if hp["compared"] else hp["why"]))
        print("; ".join(line))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("floors", cmd_floors), ("q2d", cmd_q2d)):
        p = sub.add_parser(name)
        p.add_argument("--u2", required=True)
        p.add_argument("--out", required=True)
        p.set_defaults(fn=fn)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
