"""
trackS_subspace/s4p_u2.py — S4′ U2's reader (`trackS_subspace/design-S4p.md`, frozen 2026-12-10,
Blocked 224): Q1′ per trained run, Q2′ across Tu4's three losses, Q5′ on Tt4. Written 2026-12-10
while the arms trained, before any trained arm's transition was read.

**Q1′ per run** (`cells`, then `read`): s4p's per-transition instrument on the run's own checkpoint
grid (`s4p_train.ckpt_grid(steps)`, step 0 included: our runs save it). Units are (item, t) on the
library's `val` k = 64 items in R2's tokenizer, ¼ share and 1024 context beside (S4 U2's rule). The
null is 3 fresh inits **of the arm's config** (`s4p_train.init_params(arm, k)`, k = 0, 1, 2), pooled,
as the design's Instruments say. Each step's cells are cached under a key (code, rule, null, items,
library hash, run config); a cached step under any other key is refused, as in s4p's dry run.

Beside, on the same grid, from each checkpoint (no gate; induction's rule, `s4p_known4.date`):
the prefix-matching (induction), previous-token and **self** scores (self: mean attention at offset
0, i ≥ 1, on the same repeated random tokens; the design adds it to `_probe`, and it lives here so
that `s4.py`, whose hash the running trainer records, is not edited mid-queue). Their rises give the
previous-token / self / induction order (design U2, `lit-S4p.md` Parked 1). The design's stability
rule (`s4p_train.stability`) is read from the run's log.

**Q2′** (`q2`): on the 9 Tu4 runs. First the precondition: each seed's peak P_ind = max m₃ of the
prefix-matching score; every Hapax seed's below every plain and every random-mask seed's, else
"Hapax does not suppress induction on this toy" and nothing is compared. Then per transition, if all
9 rises are read on stable runs: X and Y are **separated** iff all 3 of X's rises lie on one side of
all 3 of Y's and the nearest pair's gap (grid positions) exceeds the larger seed range. Hapax
"moves because copying's gradient is gone" iff separated from plain and from random, on the same
side of both; "moved, not beyond less signal" if separated from plain only; otherwise "not moved
beyond the seed spread". Random against plain beside.

**Q5′** (`q5`): Q1′'s readings on Tt4 (2 seeds), and induction "never forms" iff on both seeds the
rule reads "no rise", or on both seeds P_ind < 2 × the fresh Tt4 inits' largest head's prefix score.

    python -m trackS_subspace.s4p_u2 cells --run <run dir> --out <dir> [--part k/n]
    python -m trackS_subspace.s4p_u2 read  --run <run dir> --out <dir>
    python -m trackS_subspace.s4p_u2 q2 --out <dir>      # reads <dir>/<run name>/reading.json
    python -m trackS_subspace.s4p_u2 q5 --out <dir>

Tier 1, description (nothing here is registered).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from trackS_subspace import s4
from trackS_subspace import s4p

TOK_ARM = "R2"                       # the L-series tokenizer, the one every S4′ arm trains in
SEEDS_TU4 = (0, 1, 2)
SEEDS_TT4 = (0, 1)
LOSSES = ("plain", "hapax", "random")
P_IND_FACTOR = 2.0                   # placed: Q5′ "below twice the fresh inits' largest head"


class U2Refused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256((Path(s4.REPO) / "trackS_subspace/s4p_u2.py").read_bytes())
    return h.hexdigest()[:12] + "+" + s4p.code_sha()


def run_name(arm: str, loss: str, seed: int) -> str:
    return f"{arm}_{loss}_s{seed}"


# ---------------------------------------------------------------- Q2′ and Q5′ rules (pure)

def separated(x: Sequence[int], y: Sequence[int]) -> dict:
    """The design's Q2′ rule on two arms' rises (grid positions, one per seed)."""
    x, y = sorted(int(v) for v in x), sorted(int(v) for v in y)
    if not x or not y:
        raise U2Refused("an arm with no rises")
    if x[-1] < y[0]:
        side, gap = "before", y[0] - x[-1]
    elif y[-1] < x[0]:
        side, gap = "after", x[0] - y[-1]
    else:
        side, gap = None, 0
    spread = max(x[-1] - x[0], y[-1] - y[0])
    return {"side": side, "gap": gap, "spread": spread, "separated": side is not None and gap > spread}


def q2_transition(rises: Dict[str, Sequence[Optional[int]]]) -> dict:
    """One transition: ``rises[loss]`` = each stable seed's read rise as a grid position, or None
    (refused, no rise, or an unstable run). Needs all 9."""
    n = sum(v is not None for loss in LOSSES for v in rises.get(loss, ()))
    if n < 3 * len(LOSSES) or any(len(rises.get(loss, ())) != 3 for loss in LOSSES):
        return {"reading": "not asked", "why": f"{n} of 9 rises read on stable runs"}
    hp, hr, rp = (separated(rises[a], rises[b]) for a, b in (("hapax", "plain"), ("hapax", "random"),
                                                            ("random", "plain")))
    if hp["separated"] and hr["separated"] and hp["side"] == hr["side"]:
        reading = "moves because copying's gradient is gone"
    elif hp["separated"] and not hr["separated"]:      # the design's text exactly (CodeRabbit on #479)
        reading = "moved, not beyond less signal"
    else:
        reading = "not moved beyond the seed spread"
    return {"reading": reading, "hapax_vs_plain": hp, "hapax_vs_random": hr, "beside_random_vs_plain": rp,
            "beside_separated_both_opposite_sides": bool(hp["separated"] and hr["separated"]
                                                         and hp["side"] != hr["side"])}


def q2_paired(rises: Dict[str, Sequence[Optional[int]]]) -> dict:
    """Beside Q2′ (/challenge-pr on #479, finding 5; changes no reading): per seed, the paired rise
    differences in grid positions, Hapax − plain and Hapax − random (the three losses share init and data
    within a seed). None where either rise is missing."""
    def d(a, b):
        return [None if x is None or y is None else int(x) - int(y) for x, y in zip(rises[a], rises[b])]
    return {"hapax_minus_plain": d("hapax", "plain"), "hapax_minus_random": d("hapax", "random"),
            "random_minus_plain": d("random", "plain")}


def q2_precondition(p_ind: Dict[str, Sequence[float]]) -> dict:
    """Every Hapax seed's induction peak below every plain and every random-mask seed's."""
    h = list(p_ind["hapax"])
    ok = max(h) < min(p_ind["plain"]) and max(h) < min(p_ind["random"])
    return {"holds": bool(ok), "p_ind": {k: list(v) for k, v in p_ind.items()},
            "reading": None if ok else "Hapax does not suppress induction on this toy"}


def q5_never_forms(ind_rises: Sequence[Optional[int]], p_ind: Sequence[float], init_head_max: float) -> dict:
    """Q5′: induction never forms iff on both seeds the rule reads "no rise", or on both seeds
    P_ind < 2 × the fresh inits' largest head."""
    no_rise = all(r is None for r in ind_rises)
    small = all(p < P_IND_FACTOR * init_head_max for p in p_ind)
    return {"never_forms": bool(no_rise or small), "no_rise_on_all": bool(no_rise),
            "below_twice_init_on_all": bool(small), "bar": P_IND_FACTOR * init_head_max}


def self_scores(A: np.ndarray) -> Dict[str, float]:
    """``A`` (B, L, H, n, n) attention on the probe → per head the mean attention at offset 0 over
    rows i ≥ 1 (row 0 can only attend to itself), averaged over sequences."""
    n = A.shape[-1]
    d = np.diagonal(A, axis1=-2, axis2=-1)[..., 1:n]       # (B, L, H, n − 1)
    m = d.mean(axis=(0, -1))
    return {f"{l}.{h}": float(m[l, h]) for l in range(m.shape[0]) for h in range(m.shape[1])}


def grid_pos(grid: Sequence[int], step: Optional[int]) -> Optional[int]:
    return None if step is None else list(grid).index(int(step))


# ---------------------------------------------------------------- reading a run

def _run_cfg(run: Path) -> dict:
    cfg = json.loads((run / "config.json").read_text())
    done = json.loads((run / "done.json").read_text()) if (run / "done.json").exists() else {}
    if int(done.get("upto", -1)) != int(cfg["steps"]):
        raise U2Refused(f"{run}: done.json says {done.get('upto')}, not {cfg['steps']}")
    return cfg


def _weights(run: Path, step: Optional[int], init_seed: Optional[int], arm: str, device):
    from trackS_subspace import s4p_train as t
    if init_seed is not None:
        return {k: v.detach() for k, v in t.expand(t.init_params(arm, init_seed, device), arm).items()}
    return t.load_ckpt(run, step, device)


def _probe_all(w, device) -> dict:
    """Prefix, previous-token and self scores per head on `s4.rand_tokens`, with each max."""
    import torch
    from p7_motifs.formation_curve import behavioural_induction_score
    R = s4.rand_tokens()
    T = R.shape[1] // 2
    with torch.no_grad():
        _, pats, _ = s4.toy_forward(w, torch.tensor(R, device=device), True)
    A = torch.stack(pats, 1).cpu().numpy()
    pm_pairs = [(i, i - T + 1) for i in range(T, 2 * T)]
    pt_pairs = [(i, i - 1) for i in range(1, 2 * T)]
    pm = [behavioural_induction_score(A[b], pm_pairs) for b in range(len(R))]
    pt = [behavioural_induction_score(A[b], pt_pairs) for b in range(len(R))]
    keys = sorted(pm[0])
    out = {"prefix": {f"{l}.{h}": float(np.mean([x[(l, h)] for x in pm])) for l, h in keys},
           "prev": {f"{l}.{h}": float(np.mean([x[(l, h)] for x in pt])) for l, h in keys},
           "self": self_scores(A)}
    for k in ("prefix", "prev", "self"):
        out[f"{k}_max"] = max(out[k].values())
        out[f"{k}_argmax"] = max(out[k], key=out[k].get)
    return out


def _units(w, ids: Dict[str, List[int]], device, seed_key: int) -> Dict[str, dict]:
    rng = np.random.default_rng([s4.GATE_SEED, seed_key])
    out = {}
    for p in sorted(ids):
        hs, _, _ = s4.toy_states(w, ids[p], device, True)
        if not all(np.isfinite(h).all() for h in hs):
            raise U2Refused(f"{p}: a non-finite state")
        out[p] = s4p.unit_drops(hs, rng)
    return out


def _setup(run: Path):
    from trackS_subspace import s4p_train as t
    torch, device = s4._dev()
    cfg = _run_cfg(run)
    texts, lhash = s4.library_texts()
    tok, tok_sha = s4.toy_tokenizer(TOK_ARM)
    ids_all = s4.toy_ids(tok, texts)
    items = [p for p in texts if s4.top_share(ids_all[p]) <= s4.SHARE_BAR and len(ids_all[p]) <= s4.TOY_CTX]
    ids = {p: ids_all[p] for p in items}
    grid = t.ckpt_grid(int(cfg["steps"]))
    L = t.ARMS[cfg["arm"]][0]
    return torch, device, cfg, texts, lhash, items, ids, grid, L


def cells(a) -> int:
    from core.records import write_record
    run, out = Path(a.run), Path(a.out) / Path(a.run).name
    torch, device, cfg, texts, lhash, items, ids, grid, L = _setup(run)
    if a.limit:
        grid = grid[:a.limit]
    arm = cfg["arm"]
    nf = out / "null.json"
    if nf.exists():
        null = json.loads(nf.read_text())
        if null.get("code") != code_sha() or null.get("items") != items:
            raise U2Refused(f"{nf} was written under another code or item set: use a fresh --out")
    else:
        nu = [_units(_weights(run, None, k, arm, device), ids, device, 10_000 + k) for k in range(s4p.N_INIT)]
        probes = [_probe_all(_weights(run, None, k, arm, device), device) for k in range(s4p.N_INIT)]
        null = {"code": code_sha(), "arm": arm, "items": items, "init_seeds": list(range(s4p.N_INIT)),
                "null_rate": [s4p.drop_rate([u[p]["base"][t] for u in nu for p in items]) for t in range(L)],
                "null_each": [[s4p.drop_rate([u[p]["base"][t] for p in items]) for u in nu] for t in range(L)],
                "init_head_max": {k: max(pr[f"{k}_max"] for pr in probes) for k in ("prefix", "prev", "self")}}
        write_record(nf, null, require=["null_rate"],
                     allow_constant={"null_rate": "one value per transition; the inits' rates may all be 0",
                                     "null_each": "the inits' rates may all be 0"})
    rule = {"open_min": s4p.OPEN_MIN, "seen_share": s4p.SEEN_SHARE, "doses": list(s4p.DOSES),
            "dose_max": s4p.DOSE_MAX, "null_max": s4p.NULL_MAX, "p_min": s4p.P_MIN, "n_init": s4p.N_INIT}
    run_key = {k: cfg.get(k) for k in ("arm", "loss", "seed", "steps", "lr", "drop", "trainer_sha", "code")}
    key = {"code": code_sha(), "rule": rule, "null_rate": null["null_rate"], "items": items,
           "library_hash": lhash, "run": run_key}
    k, n = (int(x) for x in a.part.split("/"))
    done = 0
    for i, s in enumerate(grid):
        f = out / "steps" / f"step{s}.json"
        if f.exists():
            old = json.loads(f.read_text())
            bad = [x for x in key if old.get(x) != key[x]]
            if bad:
                raise U2Refused(f"{f} was written under another {bad}: use a fresh --out")
            done += 1
            continue
        if i % n != k:
            continue
        w = _weights(run, s, None, arm, device)
        u = _units(w, ids, device, s)
        cl = [s4p.cell_from_units(u, t, null["null_rate"][t]) for t in range(L)]
        pr = _probe_all(w, device)
        write_record(f, {"step": s, "rates": [c["rate"] for c in cl], "cells": cl, "probe": pr, **key},
                     require=["rates"], allow_constant={"rates": "one value per transition; two may be equal"})
        done += 1
        print(f"{run.name} step {s}: " + "; ".join(
            f"t{t} D {c['rate']:.2f} open {c['open']} seen {c['dose_seen']} "
            f"{'gated' if c['gated'] else 'refused ' + ','.join(c['fails'])}" for t, c in enumerate(cl))
            + f"; ind {pr['prefix_max']:.3f} prev {pr['prev_max']:.3f} self {pr['self_max']:.3f}", flush=True)
    print(f"{run.name} part {a.part}: {done} of {len(grid)} steps written")
    return 0


def read(a) -> dict:
    from core.records import write_record
    from trackS_subspace import s4p_known4 as k4
    from trackS_subspace import s4p_train as t
    run, out = Path(a.run), Path(a.out) / Path(a.run).name
    cfg = _run_cfg(run)
    grid = t.ckpt_grid(int(cfg["steps"]))
    if a.limit:
        grid = grid[:a.limit]
    L = t.ARMS[cfg["arm"]][0]
    null = json.loads((out / "null.json").read_text())
    st = {}
    for s in grid:
        f = out / "steps" / f"step{s}.json"
        if not f.exists():
            raise U2Refused(f"{f} missing: run `cells` to the end first")
        st[s] = json.loads(f.read_text())
    codes = {st[s]["code"] for s in grid}
    if len(codes) != 1:
        raise U2Refused(f"steps written under {len(codes)} codes")
    # every cached step must be this run's and this null's (CodeRabbit on #479: code agreement alone
    # would let another run with the same basename through)
    run_key = {k: cfg.get(k) for k in ("arm", "loss", "seed", "steps", "lr", "drop", "trainer_sha", "code")}
    if null.get("arm") != cfg["arm"]:
        raise U2Refused(f"null.json is {null.get('arm')}'s, the run is {cfg['arm']}")
    for s in grid:
        bad = [k for k, v in (("run", run_key), ("null_rate", null["null_rate"]), ("items", null["items"]))
               if st[s].get(k) != v]
        if bad:
            raise U2Refused(f"step {s}: the cached record's {bad} differ from this run's")
    reading = {}
    for tt in range(L):
        c = [st[s]["cells"][tt] for s in grid]
        r = s4p.date_read([x["rate"] for x in c], grid, [x["gated"] for x in c])
        for kind in ("rise", "fall"):
            d = r[kind]
            d["pos"] = grid_pos(grid, d.get("step"))
            if d.get("gated_at") is not None:
                cc = st[d["gated_at"]]["cells"][tt]
                d["dose_seen"], d["move_median"], d["fails"] = cc["dose_seen"], cc["move_median"], cc["fails"]
        r["gated_steps"] = sum(x["gated"] for x in c)
        r["fails_by_condition"] = {k: sum(k in x["fails"] for x in c) for k in ("open", "seen", "null")}
        reading[str(tt)] = r
    roles = {}
    for k in ("prefix", "prev", "self"):
        v = [st[s]["probe"][f"{k}_max"] for s in grid]
        d = k4.date(v, grid)
        roles[k] = {"rise": d["rise"], "rise_pos": grid_pos(grid, d["rise"]), "fall": d["fall"],
                    "peak": d["peak"], "peak_step": d["peak_step"], "no_rise": d["no_rise"],
                    "init_head_max": null["init_head_max"][k]}
    rows = {}
    for line in (run / "log.jsonl").read_text().splitlines():
        x = json.loads(line)
        rows[int(x["step"])] = x
    stab = t.stability(list(rows.values()))
    order = sorted([k for k in roles if roles[k]["rise"] is not None], key=lambda k: roles[k]["rise"])
    res = {"code": code_sha(), "design": "trackS_subspace/design-S4p.md U2 (Q1′)", "run": str(run),
           "config": {k: cfg.get(k) for k in ("arm", "loss", "seed", "steps", "lr", "drop", "trainer_sha", "code")},
           "grid": grid, "n_items": len(null["items"]), "null_rate": null["null_rate"],
           "series": {str(tt): [st[s]["rates"][tt] for s in grid] for tt in range(L)},
           "reading": reading, "induction": roles["prefix"], "roles": roles, "role_order": order,
           "stability": stab, "heldout_last": rows[grid[-1]]["heldout"],
           "beside_log_prefix_max_peak": max(rows[s]["prefix_max"] for s in grid)}
    write_record(out / ("reading.json" if not a.limit else f"reading_limit{a.limit}.json"), res,
                 require=["series", "grid"],
                 allow_constant={"series": "a transition's rate may sit at 0 throughout (t0 did on R2)"})
    for tt in range(L):
        x = reading[str(tt)]
        print(f"{run.name} t{tt}: peak {x['peak']:.2f} at {x['peak_step']}; rise {x['rise']['step']} "
              f"({x['rise']['status']}); fall {x['fall']['step']} ({x['fall']['status']}); "
              f"gated {x['gated_steps']} of {len(grid)}; fails {x['fails_by_condition']}")
    print(f"{run.name} induction rise {roles['prefix']['rise']} peak {roles['prefix']['peak']:.3f}; "
          f"order {order}; stability {stab}")
    return res


def _readings(out: Path, arm: str, seeds, losses) -> Dict[str, Dict[int, dict]]:
    res = {}
    for loss in losses:
        res[loss] = {}
        for s in seeds:
            f = out / run_name(arm, loss, s) / "reading.json"
            if not f.exists():
                raise U2Refused(f"{f} missing")
            res[loss][s] = json.loads(f.read_text())
    return res


def q2(a) -> dict:
    from core.records import write_record
    out = Path(a.out)
    R = _readings(out, "Tu4", SEEDS_TU4, LOSSES)
    p_ind = {loss: [R[loss][s]["induction"]["peak"] for s in SEEDS_TU4] for loss in LOSSES}
    pre = q2_precondition(p_ind)
    L = len(R["plain"][0]["reading"])
    per_t = {}
    for tt in range(L):
        rises = {loss: [R[loss][s]["reading"][str(tt)]["rise"]["pos"]
                        if R[loss][s]["reading"][str(tt)]["rise"]["status"] == "read"
                        and not R[loss][s]["stability"]["unstable"] else None for s in SEEDS_TU4]
                 for loss in LOSSES}
        per_t[str(tt)] = {"rises_pos": rises, "beside_paired": q2_paired(rises),
                          **(q2_transition(rises) if pre["holds"] else
                             {"reading": "not compared", "why": pre["reading"]})}
    unstable = {loss: [s for s in SEEDS_TU4 if R[loss][s]["stability"]["unstable"]] for loss in LOSSES}
    res = {"code": code_sha(), "design": "trackS_subspace/design-S4p.md 'Q2′'s rule'", "precondition": pre,
           "transitions": per_t, "unstable": unstable,
           "reading": pre["reading"] or {t: v["reading"] for t, v in per_t.items()},
           # the always-numeric inputs the writer checks; rises and sides may be None (CodeRabbit on #479)
           "p_ind_flat": [v for loss in LOSSES for v in p_ind[loss]]}
    write_record(out / "q2.json", res, require=["p_ind_flat"])
    print(json.dumps(res["reading"]), json.dumps(p_ind))
    return res


def q5(a) -> dict:
    from core.records import write_record
    out = Path(a.out)
    R = _readings(out, "Tt4", SEEDS_TT4, ("plain",))["plain"]
    ind = [R[s]["induction"] for s in SEEDS_TT4]
    nf = q5_never_forms([x["rise"] for x in ind], [x["peak"] for x in ind],
                        max(x["init_head_max"] for x in ind))
    # each date keeps its step and its status (read, refused by its gate with the failing condition,
    # no rise / no fall) side by side (CodeRabbit on #479)
    per_t = {t: {str(s): {k: {x: R[s]["reading"][t][k].get(x) for x in ("step", "status", "gated_at", "fails", "why")}
                          for k in ("rise", "fall")} for s in SEEDS_TT4} for t in R[0]["reading"]}
    res = {"code": code_sha(), "design": "trackS_subspace/design-S4p.md 'Q5′ on Tt4'", "induction": nf,
           "induction_by_seed": {str(s): ind[i] for i, s in enumerate(SEEDS_TT4)}, "transitions": per_t,
           "p_ind": [x["peak"] for x in ind]}
    write_record(out / "q5.json", res, require=["p_ind"])
    print(json.dumps(nf))
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=("cells", "read", "q2", "q5"))
    ap.add_argument("--run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N grid steps only (a QUICK slice)")
    ap.add_argument("--part", default="0/1", help="k/n: compute every n-th missing step from k")
    a = ap.parse_args(argv)
    r = {"cells": cells, "read": read, "q2": q2, "q5": q5}[a.cmd](a)
    return r if isinstance(r, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
