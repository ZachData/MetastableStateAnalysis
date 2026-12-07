"""B7′ (c′), a per-class position null for the kept partners (`trackB_circuit/design-B7pcp.md`,
revised after `/challenge-pr` on #461 and frozen 2026-12-05 by Claude on the user's delegation;
Blocked 221 (a)). It reads B7′ (c)'s row tables (`b7pc_types.py` ``rows``); no attention is loaded.

Two stages, each refusing on a mismatch:

1. ``gate`` (CPU): GP-N (each stratum's l + 1 offsets permuted across its rows, 200 seeds), GP-E (a
   share f of a family class's separable pairs forced kept, per (step, class)), GP-R (the vectorised
   E against a brute force, on a planted o′). The real o′–o pairing is never used: o′ is loaded only
   to be permuted within its stratum.
2. ``read`` (CPU): refuses unless the gate passed with this code on the same row tables, then per
   step and class X_T = mean(kept − E), K_T, C_T, the normalised excess, the valid-only X beside,
   with the delete-one-prompt jackknife (t₆), readings and summaries.

**Choices the design left open, fixed here before any output:**
(1) Rows: the persistent mid cells (`b7pc_types.cell_set(..., "persistent")`), queries i ≥ 16
(`b7_activity.ROW_FROM`'s N0 start is 16; design "E_r"). o = i − k, o′ = i − k2; kept is o′ = o.
(2) Strata (l, h, q) as `b7pc_types.strata`. E_r = (#{j in s: o′_j = o_r} − kept_r)/(N_s − 1).
Valid-only (beside): E^v_r = (#{j in s: o′_j = o_r} − kept_r)/(#{j in s: o′_j ≤ i_r} − [o′_r ≤ i_r]),
r itself left out (on real rows o′_r ≤ i_r always; a planted o′ can exceed i, found by GP-R); a row whose valid denominator is 0 has E^v undefined and is
left out of the valid-only X only.
(3) Not separable: a stratum with N_s = 1, or ≥ 2 rows all of one l offset; its rows are set aside
from every X (counted per class). Separability depends on o only, so plants never change it.
(4) Per prompt q and class t: n (separable rows), Σ kept, Σ E, Σ E^v and n^v; a jackknife row with
multiplicities M gives X = (M @ (Σkept − ΣE)) / (M @ n), K, C likewise, and the normalised excess
(K − C)/(1 − C) per row.
(5) Reading per (step, class): "too few" when n < 50 (`b7pc_types.MIN_ROWS`); "not separable"
when C ≥ 0.5 at the sample; "no power" when the class is in the family and GP-E at f = 0.2 failed
for that step (below 0.8 of seeds); else "beyond position" (lower edge > 0), "below position"
(upper edge < 0), "not beyond position". A family cell with 50–199 separable rows has no GP-E and
is read, flagged "no positive control".
(6′) A GP-E cell whose every planted draw reads "not separable" (C ≥ 0.5) is recorded so, not as
"no power": choice 5 reads "not separable" first (found on the first gate, prev from 4000).
(6″) After `/challenge-pr` on #462 (before the re-read): a family cell whose GP-E plant reads "not
separable" is flagged "no positive control" in the read (finding 2); GP-N also records its false
rate per step, and, beside, on the cells the C ≥ 0.5 rule sets aside, read without the rule
(findings 3, 4). Readings are unchanged.
(6) GP-E runs for **every** family (step, class) with ≥ 200 separable rows, not only from 16000
(the design's "question cells"): a superset, so stricter. The plant: GP-N's permutation, then
round(f · n) of the class's separable rows chosen at random have o′ := o.
(7) GP-N's false rate counts "beyond position" and "below position" over (seed, step) where the
reading is neither "too few" nor "not separable"; the bar 0.05 + 2√(0.05·0.95/n) binds self and
prev at n ≥ 200 (the family); the beside classes' rates are recorded.
(8) Summaries over the 8 steps: "beyond position at ≥ 6 of 8", "not beyond position at ≥ 6 of 8",
else "mixed"; the late half (16000–143000): the same at ≥ 3 of 4. Other readings are counted, not
summarised.

Re-run (from a worktree, ``METS_DATA=<main tree>/data``):
    python -m trackB_circuit.b7pcp_position gate --rows <b7pc rows> --out <dir>
    python -m trackB_circuit.b7pcp_position read --rows <b7pc rows> --gate <gate.json> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from core.records import write_record
from trackA_force.a1a import V1, prompts_hash
from trackB_circuit import b7pc_types as pc
from trackB_circuit.b2a import seed_for

STEPS = pc.STEPS
ROW_FROM = 16                               # design: N0's start (choice 1)
FAMILY = ("self", "prev")                   # design (#461 finding 3)
BESIDE = ("ind", "delim", "other")          # design: "seen in (c)"
READ = FAMILY + BESIDE
MIN_ROWS = pc.MIN_ROWS                      # 50
SEP_MAX_C = 0.5                             # design: "not separable" at C ≥ 0.5 (B7's rule)
GN_SEEDS = 200
GE_SEEDS = 10
GE_F = (0.05, 0.1, 0.2)
GE_MIN = 200
GE_PASS = 0.8
GN_GATED_N = 200
SUMMARY_MIN = 6
LATE = (16000, 32000, 54000, 143000)
LATE_MIN = 3
BIG = 1 << 20                               # offsets < 2048 in 410m's prompts


class B7pcpError(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- objects

def rows_for(rows_dir: Path, step: int, labels: bool) -> Dict:
    """Persistent-cell rows with i ≥ 16: o, o′ (if labels or for the gate), class, strata."""
    R = pc.load_rows(rows_dir, step, labels=labels)
    arr = R["arr"]
    ls = pc.cell_set(R["cells"], "persistent")
    keep = np.isin(arr["l"], ls) & (arr["i"] >= ROW_FROM)
    sub = {k: v[keep] for k, v in arr.items()}
    st = pc.strata(sub, ls)                    # mask is all True on sub
    out = {"i": sub["i"], "o": sub["i"] - sub["k"], "cls": sub["cls"].astype(np.int64),
           "inv": st["inv"], "S": st["n"], "q_of": st["q_of"], "q": sub["q"]}
    if labels:
        out["o2"] = sub["i"] - sub["k2"]
    return out


def o2_for_gate(rows_dir: Path, step: int) -> np.ndarray:
    """o′ in the same row order as `rows_for`; the gate only permutes it within strata."""
    R = pc.load_rows(rows_dir, step, labels=True)
    arr = R["arr"]
    ls = pc.cell_set(R["cells"], "persistent")
    keep = np.isin(arr["l"], ls) & (arr["i"] >= ROW_FROM)
    return (arr["i"] - arr["k2"])[keep]


def separable(o: np.ndarray, inv: np.ndarray, S: int) -> np.ndarray:
    """Choice 3: rows of strata with ≥ 2 rows and more than one l offset."""
    n = np.bincount(inv, minlength=S)
    mx = np.full(S, -1)
    mn = np.full(S, BIG)
    np.maximum.at(mx, inv, o)
    np.minimum.at(mn, inv, o)
    return (n[inv] >= 2) & (mx[inv] != mn[inv])


def chance(o: np.ndarray, o2: np.ndarray, i: np.ndarray, inv: np.ndarray, S: int):
    """Choice 2: E_r over the other rows of the stratum, and the valid-only E^v (NaN if undefined)."""
    n = np.bincount(inv, minlength=S)
    kept = (o2 == o).astype(np.int64)
    key2 = np.sort(inv.astype(np.int64) * BIG + o2)
    ko = inv.astype(np.int64) * BIG + o
    same = np.searchsorted(key2, ko, "right") - np.searchsorted(key2, ko, "left")
    with np.errstate(invalid="ignore", divide="ignore"):
        E = (same - kept) / (n[inv] - 1)
        valid = np.searchsorted(key2, inv.astype(np.int64) * BIG + i, "right") - np.searchsorted(key2, inv.astype(np.int64) * BIG, "left")
        own = (o2 <= i).astype(np.int64)          # r itself, if its o′ is valid (a plant can exceed i)
        Ev = np.where(valid - own > 0, (same - kept) / (valid - own), np.nan)
    return E, Ev


def chance_brute(o, o2, i, inv, r):
    js = [j for j in range(o.size) if inv[j] == inv[r] and j != r]
    if not js:
        return np.nan, np.nan
    e = sum(o2[j] == o[r] for j in js) / len(js)
    vj = [j for j in js if o2[j] <= i[r]]
    ev = sum(o2[j] == o[r] for j in vj) / len(vj) if vj else np.nan
    return e, ev


def sums(R: Dict, o2: np.ndarray, sep: np.ndarray, Q: int = 7) -> Dict[str, np.ndarray]:
    """Choice 4: per prompt (Q) and class (T) sums over separable rows."""
    T = len(pc.CLASSES)
    E, Ev = chance(R["o"], o2, R["i"], R["inv"], R["S"])
    kept = (o2 == R["o"]).astype(float)
    q, c = R["q"][sep], R["cls"][sep]
    out = {}
    for name, v in (("n", np.ones(sep.sum())), ("kept", kept[sep]), ("E", E[sep])):
        z = np.zeros((Q, T))
        np.add.at(z, (q, c), v)
        out[name] = z
    ok = np.isfinite(Ev[sep])
    for name, v in (("nv", np.ones(ok.sum())), ("keptv", kept[sep][ok]), ("Ev", Ev[sep][ok])):
        z = np.zeros((Q, T))
        np.add.at(z, (q[ok], c[ok]), v)
        out[name] = z
    z = np.zeros(T)
    np.add.at(z, R["cls"][~sep], 1)
    out["not_sep"] = z
    return out


def readings(sm: Dict, M: np.ndarray, no_power: Sequence[str] = (), cutoff: bool = True) -> List[Dict]:
    with np.errstate(invalid="ignore", divide="ignore"):
        n = M @ sm["n"]
        X = (M @ (sm["kept"] - sm["E"])) / n
        K = (M @ sm["kept"]) / n
        C = (M @ sm["E"]) / n
        Z = (K - C) / (1 - C)
        Xv = (M @ (sm["keptv"] - sm["Ev"])) / (M @ sm["nv"])
    out = []
    for name in READ:
        t = pc.CLASSES.index(name)
        rows = int(sm["n"][:, t].sum())
        f = lambda x: float(x) if np.isfinite(x) else None
        iv = pc._iv_jk(X[:, t]) if rows else None
        if rows < MIN_ROWS or iv is None:
            r = "too few"
        elif cutoff and C[0, t] >= SEP_MAX_C:
            r = "not separable"
        elif name in no_power:
            r = "no power"
        elif iv[0] > 0:
            r = "beyond position"
        elif iv[1] < 0:
            r = "below position"
        else:
            r = "not beyond position"
        out.append({"class": name, "reading": r, "rows": rows, "not_separable_rows": int(sm["not_sep"][t]),
                    "X": f(X[0, t]), "X_ci": iv, "K": f(K[0, t]), "C": f(C[0, t]),
                    "norm_excess": f(Z[0, t]), "norm_excess_ci": pc._iv_jk(Z[:, t]) if rows else None,
                    "X_valid": f(Xv[0, t]), "X_valid_ci": pc._iv_jk(Xv[:, t]) if rows else None})
    return out


# ---------------------------------------------------------------- the gate

def permute_within(o2: np.ndarray, inv: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each stratum's o′ multiset, reassigned to its rows uniformly at random."""
    by = np.argsort(inv, kind="stable")
    shuf = np.lexsort((rng.random(inv.size), inv))
    out = np.empty_like(o2)
    out[by] = o2[shuf]
    return out


def plant_effect(o: np.ndarray, o2p: np.ndarray, cls: np.ndarray, sep: np.ndarray, t: int, f: float,
                 rng: np.random.Generator) -> np.ndarray:
    idx = np.flatnonzero(sep & (cls == t))
    pick = rng.choice(idx, size=int(round(f * idx.size)), replace=False)
    out = o2p.copy()
    out[pick] = o[pick]
    return out


def cmd_gate(a) -> int:
    rows_dir = Path(a.rows)
    M = pc.jk_matrix(len(V1))
    gn = {n: {"n": 0, "false": 0, "per_seed_false": [0] * GN_SEEDS, "per_step": {}} for n in READ}
    # beside (#462 findings 3, 4): the false rate of cells the C ≥ 0.5 rule sets aside, read anyway
    gn_cut = {n: {"n": 0, "false": 0} for n in READ}
    ge: Dict[str, Dict] = {}
    gr = {"checked": 0, "equal": True}
    man = None
    for step in STEPS:
        R = rows_for(rows_dir, step, labels=False)
        man = pc.load_rows(rows_dir, step, labels=False)["manifest"]
        o2 = o2_for_gate(rows_dir, step)
        sep = separable(R["o"], R["inv"], R["S"])
        # GP-R on one planted o′ (seed 0), 3 strata: vectorised E against brute force
        rng = np.random.default_rng(seed_for("B7pcp", "GR", step))
        o2p = permute_within(o2, R["inv"], rng)
        del o2
        E, Ev = chance(R["o"], o2p, R["i"], R["inv"], R["S"])
        for s in rng.choice(R["S"], size=3, replace=False):
            for r in np.flatnonzero(R["inv"] == s):
                e, ev = chance_brute(R["o"], o2p, R["i"], R["inv"], r)
                same = (np.isnan(e) and np.isnan(E[r])) or abs(e - E[r]) < 1e-12
                same &= (np.isnan(ev) and np.isnan(Ev[r])) or abs(ev - Ev[r]) < 1e-12
                gr["equal"] &= bool(same)
                gr["checked"] += 1
            rows_s = R["inv"] == s
            direct = rows_s.sum() >= 2 and len(set(R["o"][rows_s].tolist())) > 1
            gr["equal"] &= bool((sep[rows_s] == direct).all())
        for sd in range(GN_SEEDS):
            rng = np.random.default_rng(seed_for("B7pcp", "GN", step, sd))
            p = permute_within(o2p, R["inv"], rng)
            sm = sums(R, p, sep)
            for r, rc in zip(readings(sm, M), readings(sm, M, cutoff=False)):
                if r["reading"] == "not separable":
                    gc = gn_cut[r["class"]]
                    gc["n"] += 1
                    gc["false"] += rc["reading"] in ("beyond position", "below position")
                if r["reading"] in ("too few", "not separable"):
                    continue
                g = gn[r["class"]]
                f = r["reading"] in ("beyond position", "below position")
                g["n"] += 1
                g["false"] += f
                g["per_seed_false"][sd] += f
                ps = g["per_step"].setdefault(str(step), {"n": 0, "false": 0})
                ps["n"] += 1
                ps["false"] += f
        for name in FAMILY:
            t = pc.CLASSES.index(name)
            n_sep = int((sep & (R["cls"] == t)).sum())
            if n_sep < GE_MIN:
                continue
            cell = ge.setdefault(str(step), {}).setdefault(name, {"separable_rows": n_sep})
            for f in GE_F:
                hit = 0
                tally: Dict[str, int] = {}
                for sd in range(GE_SEEDS):
                    rng = np.random.default_rng(seed_for("B7pcp", "GE", name, f, step, sd))
                    p = plant_effect(R["o"], permute_within(o2p, R["inv"], rng), R["cls"], sep, t, f, rng)
                    r = [x for x in readings(sums(R, p, sep), M) if x["class"] == name][0]
                    hit += r["reading"] == "beyond position"
                    tally[r["reading"]] = tally.get(r["reading"], 0) + 1
                cell[str(f)] = hit / GE_SEEDS
                cell[f"readings_{f}"] = tally
            # choice 5's order: a cell whose planted C ≥ 0.5 reads "not separable" before power is asked
            cell["not_separable_under_plant"] = cell[f"readings_{GE_F[-1]}"].get("not separable", 0) == GE_SEEDS
            cell["pass"] = cell[str(GE_F[-1])] >= GE_PASS
        print(f"gate step {step}: {R['o'].size} rows, {int(sep.sum())} separable, {R['S']} strata", flush=True)
    for name, g in gn.items():
        if g["n"]:
            g["rate"] = g["false"] / g["n"]
            g["bar"] = float(0.05 + 2 * np.sqrt(0.05 * 0.95 / g["n"]))
        g["gated"] = name in FAMILY and g["n"] >= GN_GATED_N
        g["pass"] = (not g["gated"]) or g["rate"] <= g["bar"]
    rec = {"code": code_sha(), "rows": str(rows_dir),
           "rows_sha256": {s: man["steps"][s]["sha256"] for s in man["steps"]},
           "GP_R": gr, "GP_N": gn, "GP_N_not_separable_cells": gn_cut, "GP_E": ge,
           "GP_N_pass": all(g["pass"] for g in gn.values()), "GP_R_pass": gr["equal"] and gr["checked"] > 0}
    rec["pass"] = bool(rec["GP_N_pass"] and rec["GP_R_pass"])
    rec["no_power"] = {s: [n for n, c in v.items() if not c["pass"] and not c["not_separable_under_plant"]]
                       for s, v in ge.items()}
    write_record(Path(a.out) / "gate.json", rec, require=("GP_N", "GP_E", "GP_R"))
    print(json.dumps({"pass": rec["pass"], "GP_R": gr, "GP_N_cut": gn_cut,
                      "GP_N": {k: (v.get("rate"), v.get("bar"), v["n"]) for k, v in gn.items()},
                      "GP_E": ge}, default=str))
    return 0


# ---------------------------------------------------------------- the read

def summaries(steps: Sequence[Dict]) -> Dict[str, Dict[str, str]]:
    out = {}
    for name in READ:
        rd = {x["step"]: [r for r in x["readings"] if r["class"] == name][0]["reading"] for x in steps}
        def summ(keys, need):
            b = sum(rd[k] == "beyond position" for k in keys)
            nb = sum(rd[k] == "not beyond position" for k in keys)
            counts = {r: sum(rd[k] == r for k in keys) for r in sorted(set(rd[k] for k in keys))}
            word = ("beyond position" if b >= need else "not beyond position" if nb >= need else "mixed")
            return f"{word} ({', '.join(f'{v} {k}' for k, v in counts.items())} of {len(keys)})"
        out[name] = {"all": summ(STEPS, SUMMARY_MIN), "late": summ(LATE, LATE_MIN)}
    return out


def cmd_read(a) -> int:
    rows_dir = Path(a.rows)
    gate = json.loads(Path(a.gate).read_text())
    if not gate.get("pass"):
        raise B7pcpError("the gate did not pass")
    if gate.get("code") != code_sha():
        raise B7pcpError(f"gate code {gate.get('code')} against {code_sha()}")
    man = json.loads((rows_dir / "manifest.json").read_text())
    if {s: man["steps"][s]["sha256"] for s in man["steps"]} != gate["rows_sha256"]:
        raise B7pcpError("row tables differ from the gate's")
    M = pc.jk_matrix(len(V1))
    steps = []
    for step in STEPS:
        R = rows_for(rows_dir, step, labels=True)
        sep = separable(R["o"], R["inv"], R["S"])
        no_power = gate["no_power"].get(str(step), [])
        rd = readings(sums(R, R["o2"], sep), M, no_power)
        for r in rd:
            ge = gate["GP_E"].get(str(step), {}).get(r["class"])
            if r["class"] in BESIDE:
                r["flag"] = "seen in (c); beside, not in the family"
            elif ge is None:
                r["flag"] = "no positive control (fewer than 200 separable rows)"
            elif ge["not_separable_under_plant"]:
                # #462 finding 2: the plant pushes C over 0.5, so GP-E cannot succeed here
                r["flag"] = "no positive control (the plant reads not separable)"
        steps.append({"step": step, "rows": int(R["o"].size), "separable": int(sep.sum()), "readings": rd})
    rec = {"code": code_sha(), "rows": str(rows_dir), "gate": str(a.gate), "prompts_hash": prompts_hash(),
           "family": list(FAMILY), "beside": list(BESIDE), "steps": steps, "summary": summaries(steps)}
    rec["rows_per_step"] = {str(x["step"]): x["rows"] for x in steps}
    rec["separable_per_step"] = {str(x["step"]): x["separable"] for x in steps}
    # summaries are strings and "too few" readings hold null by choice 5, so the counts are required
    write_record(Path(a.out) / "read.json", rec, require=("rows_per_step", "separable_per_step"))
    print(json.dumps(rec["summary"], indent=1))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--rows", required=True)
    g.add_argument("--out", required=True)
    d = sub.add_parser("read")
    d.add_argument("--rows", required=True)
    d.add_argument("--gate", required=True)
    d.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"gate": cmd_gate, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
