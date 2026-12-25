"""trackC_writeup/x13e.py — C8′ (i) re-gated (``design-X13e.md``): U1's loss-rise and grad-spike rule with a
trend-relative baseline. CPU, logs only. The logs, windows, twins and labels are U1's (``c8_rules``, ``c8_read``),
neither of which is edited.

    python -m trackC_writeup.x13e gate [--out DIR]     # known answer, constants, G-plant, G-null (control logs only)
    python -m trackC_writeup.x13e read [--out DIR]     # R_i on the with-transient logs, only after a passing gate
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from itertools import product
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from trackC_writeup import c8_read as cr  # noqa: E402
from trackC_writeup import c8_rules as r8  # noqa: E402

OUT = HERE / "data" / "trackC" / "x13e" / "2026-12-24"
U1 = HERE / "data" / "trackC" / "c8" / "2026-11-27-u1"
NSIG, MAD_K = 6.0, 1.4826
PLANT, PLANT_BAR, NULL_BAR = 1.5, 0.9, 0.05
MARKED = ("marked", "marked at ≥ half the peak")
FOUR = tuple(c for c in r8.CONDITIONS if c != "BP")


class X13eError(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes() + Path(r8.__file__).read_bytes()
                          + Path(cr.__file__).read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- the baselines (pure)

def theil_sen_next(y: Sequence[float]) -> float:
    """The Theil–Sen line through (0, y0) … (n−1, y_{n−1}), extrapolated to n."""
    y = np.asarray(y, float)
    n = len(y)
    i, j = np.triu_indices(n, 1)
    b = float(np.median((y[j] - y[i]) / (j - i)))
    a = float(np.median(y - b * np.arange(n)))
    return a + b * n


def residuals_trend(loss, gn, s: int) -> Tuple[float, float]:
    """(L_s − L̂_s, ln g_s − ln ĝ_s) against the trailing TRAIL updates' lines."""
    tr = range(s - r8.TRAIL, s)
    if s not in loss or any(k not in loss for k in tr):
        raise X13eError(f"update {s} or its trailing {r8.TRAIL} missing")
    return (loss[s] - theil_sen_next([loss[k] for k in tr]),
            math.log(gn[s]) - theil_sen_next([math.log(gn[k]) for k in tr]))


def residuals_u1(loss, gn, s: int) -> Tuple[float, float]:
    """U1's detector as residuals: (L_s − min, ln g_s − ln median) of the trailing updates."""
    tr = range(s - r8.TRAIL, s)
    if s not in loss or any(k not in loss for k in tr):
        raise X13eError(f"update {s} or its trailing {r8.TRAIL} missing")
    return (loss[s] - min(loss[k] for k in tr),
            math.log(gn[s]) - math.log(float(np.median([gn[k] for k in tr]))))


def constants_trend(loss, gn, span: Tuple[int, int] = r8.CONST_SPAN) -> Dict:
    res = np.array([residuals_trend(loss, gn, s) for s in range(span[0] + r8.TRAIL, span[1] + 1)])
    sl, sg = (MAD_K * float(np.median(np.abs(res[:, k] - np.median(res[:, k])))) for k in (0, 1))
    return {"span": list(span), "sigma_L": sl, "sigma_g": sg, "delta_L": max(r8.DL_FLOOR, NSIG * sl),
            "kappa": max(r8.K_FLOOR, math.exp(NSIG * sg))}


class Detector:
    """A baseline with its constants; residuals are cached per log (keyed by ``id``)."""

    def __init__(self, resid: Callable, delta_L: float, kappa: float):
        self.resid, self.dl, self.lk = resid, delta_L, math.log(kappa)
        self.kappa, self._c = kappa, {}

    def events(self, log: Tuple[Mapping, Mapping], s: int) -> Tuple[bool, bool]:
        key = (id(log[0]), id(log[1]), s)
        if key not in self._c:
            a, b = self.resid(log[0], log[1], s)
            self._c[key] = (a > self.dl, b > self.lk)
        return self._c[key]

    def all_events(self, log, lo: int, hi: int, branch: Optional[int]) -> r8.Events:
        out: r8.Events = {"loss": set(), "grad": set()}
        for s in range(max(lo + 1, r8.first_update(branch)), hi + 1):
            e = self.events(log, s)
            for kind, hit in zip(r8.KINDS, e):
                if hit:
                    out[kind].add(s)
        return out


def condition(det: Detector, log, twin, lo: int, hi: int, branch: Optional[int]) -> Dict:
    """``c8_rules.condition`` with the detector's events."""
    sp = r8.span_of(log[0].keys(), branch)
    if lo + 1 < sp[0] or hi > sp[1]:
        raise X13eError(f"window ({lo}, {hi}] outside the span {sp}")
    ev = det.all_events(log, sp[0] - 1, sp[1], branch)
    tw = det.all_events(twin, sp[0] - 1, sp[1], branch) if twin is not None else None
    cnt = r8.counted(ev, tw)
    inw = {k: sorted(s for s in cnt[k] if lo < s <= hi) for k in r8.KINDS}
    return {"window": [lo, hi], "events": inw, "has_event": bool(inw["loss"] or inw["grad"]),
            "background": r8.background(cnt, lo, hi, sp)}


def label(conds: Mapping[str, dict], bk_clean: bool) -> str:
    """R_i over the five conditions (``c8_rules.label``), or over the four without B_P (the fallback)."""
    if set(conds) == set(r8.CONDITIONS):
        return r8.label(conds, bk_clean)["label"]
    if set(conds) != set(FOUR):
        raise X13eError(f"conditions {sorted(conds)}")
    if any(conds[c]["background"]["refused"] for c in FOUR):
        return "refused"
    has = {c: conds[c]["has_event"] for c in FOUR}
    p3 = r8.pi(conds, (("F", "Fh"), ("Fp",), ("Ft",)))
    p2 = r8.pi(conds, (("F", "Fh"), ("Fp",)))
    if all(has.values()) and p3 <= r8.PI_BAR:
        return "marked"
    if has["F"] and has["Fp"] and has["Fh"] and not has["Ft"] and p2 <= r8.PI_BAR:
        return "marked at ≥ half the peak"
    return "silent" if not any(has.values()) else "mixed"


def plant(det: Detector, loss, gn, twin, win: Tuple[int, int], branch: Optional[int], m: float = PLANT) -> Dict:
    """One planted rise at a time at each window position; the share found, per kind, with the twin unplanted."""
    lo, hi = win
    pos = list(range(max(lo + 1, r8.first_update(branch)), hi + 1))
    found = {"loss": 0, "grad": 0}
    for s in pos:
        for i, kind in enumerate(r8.KINDS):
            L, G = dict(loss), dict(gn)
            if kind == "loss":
                L[s] += m * det.dl
            else:
                G[s] *= det.kappa ** m
            a, b = det.resid(L, G, s)
            hit = (a > det.dl, b > det.lk)[i]
            if hit and twin is not None and det.events(twin, s)[i]:
                hit = False
            found[kind] += bool(hit)
    return {"positions": len(pos), **{f"share_{k}": found[k] / len(pos) for k in r8.KINDS}}


def family_after_plant(plants: Mapping[str, Dict]) -> Optional[Tuple[str, ...]]:
    """The family the fallback leaves: all five if every window passes, the four without B_P if only B_P's stand-ins
    fail, None (refusal) otherwise. Keys are "condition:arm"."""
    bad = {k.split(":")[0] for k, v in plants.items()
           if min(v["share_loss"], v["share_grad"]) < PLANT_BAR}
    if not bad:
        return r8.CONDITIONS
    return FOUR if bad == {"BP"} else None


# ---------------------------------------------------------------- the gate (control logs only)

def placements(det: Detector, lg, wins: Dict[str, Tuple[int, int]], bp_arm: str, family: Sequence[str],
               joint_only: bool = False) -> Dict[str, str]:
    """G-null labels per placement. Each stand-in log shifts on its own (``joint_only``: all together, U1's way)."""
    arms = {c: (bp_arm if c == "BP" else cr.STAND_IN[c]) for c in family}
    groups: Dict[str, List[str]] = {}
    for c, a in arms.items():
        groups.setdefault(a, []).append(c)

    def shifted(c, k):
        lo, hi = wins[c]
        return lo + k * (hi - lo), hi + k * (hi - lo)

    ranges = {a: r8.shift_range({c: wins[c] for c in cs},
                                {c: r8.span_of(lg(a)[0].keys(), cr._branch(a)) for c in cs})
              for a, cs in groups.items()}
    cache: Dict[Tuple[str, str, int], dict] = {}

    def cond(c, a, k):
        if (c, a, k) not in cache:
            twin = lg("BO") if a == "BK" else None
            cache[(c, a, k)] = condition(det, lg(a), twin, *shifted(c, k), cr._branch(a))
        return cache[(c, a, k)]

    clean_arms = (("BKO",) if bp_arm == "BK" else ("BK", "BKO")) if "BP" in family else ()
    names = list(groups)
    if joint_only:
        ks = sorted(set.intersection(*(set(ranges[a]) for a in names)))
        combos = [tuple(k for _ in names) for k in ks]
    else:
        combos = list(product(*(ranges[a] for a in names)))
    out = {}
    for combo in combos:
        shift = dict(zip(names, combo))
        conds = {c: cond(c, arms[c], shift[arms[c]]) for c in family}
        dirty = False
        if clean_arms:
            k = shift[bp_arm]
            for a in clean_arms:
                if (("clean", a, k)) not in cache:
                    cache[("clean", a, k)] = condition(det, lg(a), lg("BO"), *shifted("BP", k), cr._branch(a))
                dirty = dirty or cache[("clean", a, k)]["has_event"]
        key = ",".join(f"{a}{shift[a]:+d}" for a in names) if not joint_only else str(combo[0])
        out[key] = label(conds, not dirty)
    return out


def share_marked(labels: Mapping[str, str]) -> Tuple[Optional[float], int]:
    read = [x for x in labels.values() if x != "refused"]
    return (sum(x in MARKED for x in read) / len(read) if read else None), len(read)


def slots(bp_arm: str) -> List[Tuple[str, str]]:
    return [(c, cr.STAND_IN[c]) for c in r8.CONDITIONS] + ([("BP", "BO")] if bp_arm == "BO" else [])


def plants_for(det: Detector, lg, wins, bp_arm: str) -> Dict[str, Dict]:
    out = {}
    for c, a in slots(bp_arm):
        loss, gn = lg(a)
        twin = lg("BO") if a == "BK" else None
        out[f"{c}:{a}"] = plant(det, loss, gn, twin, wins[c], cr._branch(a))
    return out


def known_answer(lg, ref: Dict) -> Dict:
    """U1's baseline through this code against U1's gate.json."""
    cst = json.loads((U1 / "constants.json").read_text())["constants"]
    g = json.loads((U1 / "gate.json").read_text())
    det = Detector(residuals_u1, cst["delta_L"], cst["kappa"])
    bad = []
    for k in ref["gated"]:
        wins = {c: tuple(ref["per_tau"][k][c]["window"]) for c in r8.CONDITIONS}
        bp = g["G-null"][k]["bp_stand_in"]
        for key, v in plants_for(det, lg, wins, bp).items():
            want = g["G-plant"][k]["per_window"][key]
            for kind in r8.KINDS:
                if abs(v[f"share_{kind}"] - want[f"share_{kind}"]) > 1e-12:
                    bad.append(f"{k} {key} {kind}: {v[f'share_{kind}']} vs {want[f'share_{kind}']}")
        got = placements(det, lg, wins, bp, r8.CONDITIONS, joint_only=True)
        if got != g["G-null"][k]["labels"]:
            bad.append(f"{k} G-null labels {got} vs {g['G-null'][k]['labels']}")
    return {"mismatches": bad, "pass": not bad}


def gate(out: Path) -> Dict:
    from core.records import write_record
    ref = json.loads((U1 / "reference.json").read_text())
    lg = cr.Logs(allow_all=False)
    res: Dict = {"design": "trackC_writeup/design-X13e.md", "code": code_sha(),
                 "reference": hashlib.sha256((U1 / "reference.json").read_bytes()).hexdigest()[:12],
                 "known_answer": known_answer(lg, ref), "per_tau": {}}
    if not res["known_answer"]["pass"]:
        raise X13eError(f"the known answer fails: {res['known_answer']['mismatches'][:5]}")
    c = constants_trend(*lg("A0"))
    res["constants"] = c
    det = Detector(residuals_trend, c["delta_L"], c["kappa"])
    ok = True
    for k in ref["gated"]:
        wins = {cnd: tuple(ref["per_tau"][k][cnd]["window"]) for cnd in r8.CONDITIONS}
        bp = cr._bp_stand_in(lg, wins["BP"])
        pl = plants_for(det, lg, wins, bp)
        res["per_tau"][k] = {"bp_stand_in": bp, "G-plant": pl}
    plants = {f"{key} @{k}": v for k, t in res["per_tau"].items() for key, v in t["G-plant"].items()}
    family = family_after_plant({k: v for k, v in plants.items()})
    res["family"] = None if family is None else list(family)
    if family is None:
        ok = False
    else:
        for k in ref["gated"]:
            t = res["per_tau"][k]
            wins = {cnd: tuple(ref["per_tau"][k][cnd]["window"]) for cnd in r8.CONDITIONS}
            labels = placements(det, lg, wins, t["bp_stand_in"], family)
            share, n = share_marked(labels)
            t["G-null"] = {"readable": n, "placements": len(labels), "share_marked": share,
                           "counts": {x: sum(v == x for v in labels.values()) for x in set(labels.values())},
                           "pass": bool(share is not None and share <= NULL_BAR)}
            ok &= t["G-null"]["pass"]
    res["pass"] = bool(ok)
    res["logs"] = lg.opened
    write_record(out / "gate.json", res, require=["per_tau"], allow_constant={})
    return res


# ---------------------------------------------------------------- the read

def read(out: Path) -> Dict:
    from core.records import write_record
    g = json.loads((out / "gate.json").read_text())
    if not g["pass"]:
        raise X13eError("the gate did not pass: the rule is refused (design-X13e.md)")
    if g["code"] != code_sha():
        raise X13eError(f"gate.json was written by code {g['code']}, not {code_sha()}")
    ref = json.loads((U1 / "reference.json").read_text())
    c, family = g["constants"], tuple(g["family"])
    det = Detector(residuals_trend, c["delta_L"], c["kappa"])
    lg = cr.Logs(allow_all=True)
    res: Dict = {"design": g["design"], "code": code_sha(), "family": list(family), "per_tau": {}}
    for k in ref["gated"]:
        pt = ref["per_tau"][k]
        conds = {cnd: condition(det, lg(cnd), lg(cr.TWIN[cnd]), *pt[cnd]["window"], cr._branch(cnd)) for cnd in family}
        beside = {cnd: condition(det, lg(cnd), lg(cr.TWIN[cnd]), *pt[cnd]["window"], cr._branch(cnd))
                  for cnd in tuple(cr.BESIDE) + tuple(x for x in r8.CONDITIONS if x not in family)}
        clean = {a: condition(det, lg(a), lg("BO"), *pt["BP"]["window"], cr._branch(a)) for a in ("BK", "BKO")}
        res["per_tau"][k] = {"label": label(conds, not any(v["has_event"] for v in clean.values())),
                             "conditions": conds, "beside": beside, "bk_bko": clean}
    labs = {v["label"] for v in res["per_tau"].values()}
    res["joint"] = labs.pop() if len(labs) == 1 else "mixed across τ"
    res["logs"] = lg.opened
    # a background share is legitimately None where a condition has < 4 blocks (refused), so the populated check is
    # on the counts of events in the windows
    res["n_events"] = [len(c["events"][kind]) for t in res["per_tau"].values()
                       for c in list(t["conditions"].values()) + list(t["beside"].values()) for kind in r8.KINDS]
    write_record(out / "reading.json", res, require=["n_events"],
                 allow_constant={"n_events": "every window may hold no event: that is the label 'silent'"})
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("gate", "read"))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "gate":
        r = gate(a.out)
        print(json.dumps({"known": r["known_answer"]["pass"], "constants": r["constants"], "family": r["family"],
                          "pass": r["pass"]}, ensure_ascii=False))
        for k, t in r["per_tau"].items():
            print(k, "G-plant", {key: (round(v["share_loss"], 3), round(v["share_grad"], 3))
                                 for key, v in t["G-plant"].items()}, "G-null", t.get("G-null", "not read"))
        return 0
    r = read(a.out)
    print(json.dumps({"family": r["family"], "joint": r["joint"]}, ensure_ascii=False))
    for k, t in r["per_tau"].items():
        print(k, t["label"], {c: (v["events"], v["background"]["b"]) for c, v in t["conditions"].items()})
        print("  beside", {c: v["events"] for c, v in t["beside"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
