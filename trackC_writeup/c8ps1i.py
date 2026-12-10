"""
trackC_writeup/c8ps1i.py — C8′ (s1′i): the 1.58 switch on the third order (`design-C8ps1i.md`).
The arms (``c8ps1i_train.py``: 1.58 at a set of updates in 257–264 on order 3, BKM_3's recipe) are
checked against BKM_3, recorded by (n2)'s producer unchanged, and S-read against the twin BK_3 by
`c8ps1`'s count, the self-check reproducing (p)'s pinned S for BKd158_3. ``r_sw``, ``next_arms`` and
``r_2x2`` are the design's rules, pure (tested in `tests/test_trackC_c8ps1i.py`, with the design's
calibration on order R's curve). Each arm's S reading is pinned in `c8ps1i_pins.py` (outside
``code_sha``) after it is written; ``read`` takes only pinned readings.

    export METS_DATA=/run/media/system/WDS_500/Mets/data; O="$METS_DATA/trackC/c8p/2026-12-09-s1i"
    python -m trackC_writeup.c8ps1i check --arm BKd158w6_3                    # CPU
    python -m trackC_writeup.c8ps1i arm-records --arm BKd158w6_3 --out "$O/arm"   # ≈ 5 GPU-min
    python -m trackC_writeup.c8ps1i s --arm BKd158w6_3 --out "$O/s/BKd158w6_3"    # CPU; then pin it
    python -m trackC_writeup.c8ps1i read --out "$O"                           # CPU: R_sw, R_2x2
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps1e as se
from trackC_writeup import c8ps1i_train as ti

DESIGN = "trackC_writeup/design-C8ps1i.md"
ARMS = ti.ARMS
W5, W6, Q, SK, W8 = "BKd158w5_3", "BKd158w6_3", "BKd158q_3", "BKd158sk_3", "BKd158w8_3"
W6B = "BKd158w6b_3"          # w6's same-recipe re-run (Blocked 229, the user's, 2026-12-10); read by `rerun` only
RERUN_R = {"paired": -0.18, "ci": [-0.25, -0.10], "S_w6": 1.63, "S_w6b": 1.45,
           "from": "status-C.md, C8′ (s1′h) on one page (w6b on order R)"}
BASE, TWIN, D16 = "BKM_3", "BK_3", "BKd158_3"
HDD = s1.HDD
ROOTS = {**{a: HDD / "s1i" / a for a in ARMS}, BASE: HDD / "n2" / BASE, TWIN: HDD / "n2" / TWIN,
         D16: HDD / "p" / D16}
OUT = "trackC/c8p/2026-12-09-s1i"
RECS = {**{a: OUT + "/arm" for a in ARMS}, TWIN: "trackC/c8p/2026-12-06-n2", D16: "trackC/c8p/2026-12-06-p"}
P_S = se.P_S                                   # (p)'s pinned reading: BKd158_3's S, S16
STATES6 = se.STATES6
SAME_META = tuple(f for f in se.SAME_META if f != "window")
N_BOOT, SEED = 5000, 0
ON5_F, OFF6_F, RATIO = 0.15, 0.10, 2.5
ON5, SWITCH, OFF6, GRADED = "on by 5", "switch at 5→6", "not on by 6", "graded at 5→6"
NEXT = {SWITCH: (Q, SK), ON5: (Q,), OFF6: (W8,), GRADED: (Q, W8)}
SUPER, SUB, ADD = "superadditive", "subadditive", "additive"
#: read.json's constant-allowed paths (`core.records.write_record`)
READ_ALLOW = {"inputs": "hashes", "pass": "one boolean", "next": "names",
              "sw/ci_S6_minus_S5": "a point CI when the paired difference is constant (two null arms); "
                                   "CodeRabbit on #477",
              "beside_logs_258_264": "lr is constant in a window by design"}


class C8ps1iRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8ps1i.py", "trackC_writeup/c8ps1i_train.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def s_sha() -> Dict[str, Optional[str]]:
    import importlib
    from trackC_writeup import c8ps1i_pins as pins
    return {arm: importlib.reload(pins).S_SHA.get(arm) for arm in ARMS}


# ---------------------------------------------------------------- the rules (pure)

def boot_idx(n: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """One (n_boot, n) resample of item indices, shared by every paired statistic."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def ci_of(x: Sequence[float], idx: np.ndarray) -> list:
    b = np.asarray(x, float)[idx].mean(axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def r_sw(ok: bool, s5: Sequence[float], s6: Sequence[float], S16: float) -> dict:
    """R_sw (the design's table; first match wins) on the two arms' per-item S (the same items)."""
    s5, s6 = np.asarray(s5, float), np.asarray(s6, float)
    if s5.shape != s6.shape or s5.ndim != 1 or not len(s5):
        raise C8ps1iRefused(f"S per item: shapes {s5.shape}, {s6.shape}")
    S5, S6 = float(s5.mean()), float(s6.mean())
    idx = boot_idx(len(s5))
    ci_d = ci_of(s6 - s5, idx)
    ratio = S6 / S5 if S5 > 0 else (math.inf if S6 > 0 else 0.0)
    if not ok:
        label = s1.CHECK_FAILED
    elif S5 > ON5_F * S16:
        label = ON5
    elif ratio >= RATIO and ci_d[0] > 0:
        label = SWITCH
    elif S6 < OFF6_F * S16:
        label = OFF6
    else:
        label = GRADED
    return {"R_sw": label, "S5": S5, "S6": S6, "S16": S16,
            "ratio": ratio if math.isfinite(ratio) else "inf (S5 <= 0 < S6)", "ci_S6_minus_S5": ci_d,
            "ci_S5": ci_of(s5, idx), "ci_S6": ci_of(s6, idx), "on5_at": ON5_F * S16, "off6_at": OFF6_F * S16}


def next_arms(label: str) -> tuple:
    """The arms the design runs after R_sw's label (none after a failed check)."""
    return NEXT.get(label, ())


def r_2x2(ok: bool, q: Sequence[float], sk: Sequence[float], w5: Sequence[float], w6: Sequence[float]) -> dict:
    """R_2x2 on (s2⁸)'s cells: q both at the peak, sk 262 only at 1.58, w5 261 only, w6 both. The
    interaction I = w6 − sk − w5 + q with its paired CI; the main effects from the corner beside."""
    q, sk, w5, w6 = (np.asarray(x, float) for x in (q, sk, w5, w6))
    if not q.shape == sk.shape == w5.shape == w6.shape or not len(q):
        raise C8ps1iRefused("the four cells' S per item differ in shape")
    idx = boot_idx(len(q))
    inter = w6 - sk - w5 + q
    ci_i = ci_of(inter, idx)
    if not ok:
        label = s1.CHECK_FAILED
    elif ci_i[0] > 0:
        label = SUPER
    elif ci_i[1] < 0:
        label = SUB
    else:
        label = ADD
    m = {k: float(v.mean()) for k, v in (("q", q), ("sk", sk), ("w5", w5), ("w6", w6))}
    out = {"R_2x2": label, "I": float(inter.mean()), "ci_I": ci_i, "cells": m,
           "main_261": float((w5 - q).mean()), "ci_main_261": ci_of(w5 - q, idx),
           "main_262": float((sk - q).mean()), "ci_main_262": ci_of(sk - q, idx),
           "262_minus_261": float((sk - w5).mean()), "ci_262_minus_261": ci_of(sk - w5, idx)}
    if all(v > 0 for v in m.values()):
        lg = {k: math.log(v) for k, v in m.items()}
        out["ln"] = {"I": lg["w6"] - lg["sk"] - lg["w5"] + lg["q"], "main_261": lg["w5"] - lg["q"],
                     "main_262": lg["sk"] - lg["q"], "sk_frac_w5_to_w6": (lg["sk"] - lg["w5"]) / (lg["w6"] - lg["w5"])}
    return out


# ---------------------------------------------------------------- an arm's check, records and S

def check(arm: str) -> dict:
    """The arm against BKM_3: the recipe's fields equal but the window, the factor 1.58 at exactly
    its high-rate updates, the logs cover 257–352 with that lr, the loss at 257 equal, 256 shared,
    288 different."""
    from core import train_guard as tg
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8pop_twin as tw
    if arm not in ARMS:
        raise C8ps1iRefused(f"arm {arm}")
    b, o = ROOTS[arm], ROOTS[BASE]
    if tg.refusal(b) is not None:
        raise C8ps1iRefused(f"{arm} was refused: {tg.refusal(b)}")
    if not (b / "done.json").exists():
        raise C8ps1iRefused(f"{arm} has no done.json")
    for s in (256,) + STATES6:
        tg.check_readable(b, s)
    mb, mo = (json.loads((r / "meta.json").read_text()) for r in (b, o))
    diff = [f for f in SAME_META if mb.get(f) != mo.get(f)]
    hi = list(ti.HIGH[arm])
    if diff or float(mb.get("factor", -1)) != ti.FACTOR[arm] or mb.get("recipe_of") != BASE \
            or mb.get("high") != hi or mb.get("window") != [min(hi), max(hi)]:
        raise C8ps1iRefused(f"{arm}'s meta.json differs from BKM_3's at {diff}, or factor {mb.get('factor')}, "
                            f"high {mb.get('high')}, window {mb.get('window')}")
    lb, lo = se._log(b), se._log(o)
    if sorted(lb) != list(range(257, ti.until(arm) + 1)) or sorted(lb) != sorted(lo):
        raise C8ps1iRefused("the logs cover different updates")
    bad = [s for s in lb if not np.isclose(lb[s]["lr"], ti.rate(arm, s) * cp.PEAK, rtol=1e-9, atol=0)]
    if bad:
        raise C8ps1iRefused(f"lr not 1.58 × peak at {hi} and the peak elsewhere, at {bad[:5]}")
    d0 = abs(lb[257]["loss"] - lo[257]["loss"])
    if d0 > tw.LOSS0_TOL:
        raise C8ps1iRefused(f"loss at 257 differs by {d0:.2e}")
    same = {s: (b / "ckpt" / f"step{s}" / "model.safetensors").read_bytes()
            == (o / "ckpt" / f"step{s}" / "model.safetensors").read_bytes() for s in (256, 288)}
    if not same[256] or same[288]:
        raise C8ps1iRefused(f"256 must be shared and 288 must differ: {same}")
    res = {"arm": arm, "loss257_diff": d0, "meta_fields_equal": list(SAME_META), "high": hi,
           "updates": len(lb), "ckpt_identical": {str(k): v for k, v in same.items()}}
    print(json.dumps({"check": "pass", **res}))
    return res


def _check_rec(r: dict, arm: str, s: int, item_sha: str, f: Path) -> None:
    from trackC_writeup import c8pn2 as n2
    if r.get("code") != n2.code_sha() or r.get("deps") != n2.deps() or r.get("arm") != arm \
            or r.get("step") != s or r.get("item_sha") != item_sha \
            or Path(r.get("source", "")).resolve() != (ROOTS[arm] / "ckpt" / f"step{s}").resolve():
        raise C8ps1iRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def arm_records(a) -> int:
    """(s1′f)'s `arm-records` loop ((p)'s, (n2)'s producer unchanged), for an order-3 arm."""
    from core import library
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn2 as n2
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    from trackC_writeup import c8pp as pp
    arm = a.arm
    if arm not in ARMS:
        raise C8ps1iRefused(f"arm-records needs --arm {'|'.join(ARMS)}")
    out = Path(a.out).resolve()
    if out != (s1.DATA / RECS[arm]).resolve():
        raise C8ps1iRefused(f"--out {out} is not {s1.DATA / RECS[arm]}")
    pp._ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ps1iRefused("the library's val prefix is not the one U1c read")
    check(arm)
    items = n2._items()
    torch, device, tok, cr = cm._setup()
    first = True
    for s in STATES6:
        todo = []
        for it in items:
            f = n2.rec_path(out, arm, s, it.key)
            if f.exists():
                _check_rec(json.loads(f.read_text()), arm, s, it.sha256, f)
            else:
                todo.append(it)
        if not todo:
            continue
        ck = ROOTS[arm] / "ckpt" / f"step{s}"
        model = cr.load_local(ck, device)
        n_states = model.config.num_hidden_layers + 1
        for it in todo:
            rec = n2._record(model, tok, device, it, arm, s, ck, n_states)
            f = n2.rec_path(out, arm, s, it.key)
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec) + "\n")  # json-writer: one forward pass's raw record, read back by s
            os.replace(tmp, f)
            if first:
                print(f"first record populated: {arm} {s} {it.key} n {rec['n']} e1c[0] {rec['e1c'][0]:.6f}",
                      flush=True)
                first = False
        del model
        torch.cuda.empty_cache()
    return 0


def counts(arm: str, items) -> dict:
    return se.counts(s1.DATA / RECS[arm], arm, items)


def s_read(a) -> int:
    """An arm's S against BK_3 by `c8ps1`'s count. Self-check: the same count reproduces (p)'s pinned
    S for BKd158_3 exactly."""
    from core.records import write_record
    from trackC_writeup import c8pn2 as n2
    from trackC_writeup import c8po as co
    arm = a.arm
    if arm not in ARMS:
        raise C8ps1iRefused(f"arm {arm}")
    out = Path(a.out).resolve()
    f0 = out / "reading.json"
    if f0.exists():                          # any arm's pinned reading, not only this arm's (CodeRabbit on #477)
        h0 = hashlib.sha256(f0.read_bytes()).hexdigest()[:12]
        held = [x for x, h in s_sha().items() if h == h0]
        if held:
            raise C8ps1iRefused(f"{f0} is {held[0]}'s pinned S reading: write a re-run to another --out")
    chk = check(arm)
    items = s1._items()
    for s in s1.STATES:
        for it in items:
            f = n2.rec_path(s1.DATA / RECS[arm], arm, s, it.key)
            _check_rec(json.loads(f.read_text()), arm, s, it.sha256, f)
    taus = list(s1.TAUS)
    pinned_p = co._pinned(*P_S)
    cb = counts(TWIN, items)
    cd, cx = counts(D16, items), counts(arm, items)
    checks = {"S_BKd158_3_equals_p": all((cd[k] - cb[k]).sum(axis=1).tolist() == pinned_p["S"][D16][k] for k in taus)}
    S = {k: (cx[k] - cb[k]).sum(axis=1).tolist() for k in taus}
    per_state = {k: (cx[k] - cb[k]).mean(axis=0).tolist() for k in taus}
    S16 = {k: float(np.mean(pinned_p["S"][D16][k])) for k in taus}
    if any(len(v) != len(items) for v in S.values()):
        raise C8ps1iRefused(f"{arm}'s S: not one value per item")
    ok = bool(all(checks.values()))
    body = {"design": DESIGN, "code": code_sha(), "what": f"{arm}'s S over BK_3 (order 3)", "arm": arm,
            "check": chk, "checks": checks, "pass": ok, "split": "val", "k": len(items), "taus": taus,
            "states": list(s1.STATES), "S": {arm: S}, "S_mean": {k: float(np.mean(v)) for k, v in S.items()},
            "per_state": per_state, "S16": S16,
            "frac_items_pos": {k: float((np.asarray(v) > 0).mean()) for k, v in S.items()}}
    write_record(out / "reading.json", body, require=(("S",),),
                 allow_constant={"check": "identical starts give 0 at 257", "checks": "True when they pass",
                                 "S": "an arm with no excess at every item is a result (lengths checked)"})
    t = s1.BAR_TAU
    print(json.dumps({"pass": ok, "checks": checks, "S_mean": round(body["S_mean"][t], 4), "S16": S16[t],
                      "frac_items_pos": body["frac_items_pos"][t]}))
    return 0 if ok else 1


# ---------------------------------------------------------------- the read

def _pinned_S(out: Path, arm: str, pins: Mapping[str, Optional[str]]) -> dict:
    from trackC_writeup import c8po as co
    if not pins.get(arm):
        raise C8ps1iRefused(f"{arm}'s S reading is not pinned in c8ps1i_pins.py")
    rel = f"{OUT}/s/{arm}/reading.json"
    r = co._pinned(rel, pins[arm])
    if r.get("arm") != arm or r.get("design") != DESIGN:
        raise C8ps1iRefused(f"{rel}: arm {r.get('arm')}, design {r.get('design')}")
    return r


def _logs_beside(arms: Sequence[str]) -> dict:
    out = {}
    for x in arms:
        lg = se._log(ROOTS[x])
        out[x] = {str(s): {k: lg[s][k] for k in ("lr", "loss", "grad_norm")} for s in range(258, 265)}
    return out


def read(a) -> int:
    from core.records import write_record
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT).resolve():
        raise C8ps1iRefused(f"--out {out} is not {s1.DATA / OUT}")
    t = s1.BAR_TAU
    pins = s_sha()
    r5, r6 = _pinned_S(out, W5, pins), _pinned_S(out, W6, pins)
    S16 = r6["S16"][t]
    if r5["S16"][t] != S16:
        raise C8ps1iRefused("the two readings name different S16")
    ok = bool(r5["pass"] and r6["pass"])
    sw = r_sw(ok, r5["S"][W5][t], r6["S"][W6][t], S16)
    nxt = next_arms(sw["R_sw"])
    have = {x: _pinned_S(out, x, pins) for x in nxt if pins.get(x)}
    body = {"design": DESIGN, "code": code_sha(), "tau": t, "pass": ok,
            "inputs": {x: pins[x] for x in ARMS if pins.get(x)}, "sw": sw, "next": list(nxt),
            "next_read": sorted(have)}
    if Q in have and SK in have:
        ok2 = ok and have[Q]["pass"] and have[SK]["pass"]
        body["two_by_two"] = r_2x2(ok2, have[Q]["S"][Q][t], have[SK]["S"][SK][t], r5["S"][W5][t], r6["S"][W6][t])
        body["two_by_two_R"] = {"q": 0.18, "sk": 0.78, "w5": 0.32, "w6": 1.63, "I": 0.71,
                                "from": "status-C.md, C8′ (s2⁸) on one page"}
    allr = {W5: r5, W6: r6, **have}
    body["beside"] = {x: {"S": r["S_mean"], "per_state": r["per_state"], "frac_items_pos": r["frac_items_pos"],
                          "S_over_S16": r["S_mean"][t] / S16} for x, r in allr.items()}
    body["beside_order_R_over_S16"] = {"4": 0.18 / 5.61, "5": 0.32 / 5.61, "6": 1.63 / 5.61, "6b": 1.45 / 5.61,
                                       "8": 2.41 / 5.61, "sk": 0.78 / 5.61}
    body["beside_logs_258_264"] = _logs_beside(sorted(allr) + [TWIN])
    name = "read.json"
    write_record(out / name, body, require=(("sw", "ci_S6_minus_S5"),),
                 allow_constant=READ_ALLOW)
    print(json.dumps({"R_sw": sw["R_sw"], "S5": sw["S5"], "S6": sw["S6"], "ratio": sw["ratio"],
                      "ci_d": sw["ci_S6_minus_S5"], "next": nxt,
                      "R_2x2": body.get("two_by_two", {}).get("R_2x2"), "I": body.get("two_by_two", {}).get("I")}))
    return 0


def rerun_stats(w6: Sequence[float], w6b: Sequence[float], sk: Sequence[float]) -> dict:
    """Descriptive (design-C8ps1i.md, "Proposed 2026-12-09 (15:15)", extended 2026-12-10): S_w6b with
    its CI, the paired w6b − w6 and w6b − sk with CIs (one shared resample), the item correlation
    with w6 and the share of items equal. No label."""
    a, b, c = (np.asarray(x, float) for x in (w6, w6b, sk))
    if not (len(a) == len(b) == len(c)) or len(a) < 2:
        raise C8ps1iRefused("rerun: the three S series are not one value per item each")
    idx = boot_idx(len(a))
    return {"S_w6": float(a.mean()), "S_w6b": float(b.mean()), "ci_S_w6b": ci_of(b, idx),
            "w6b_minus_w6": float((b - a).mean()), "ci_w6b_minus_w6": ci_of(b - a, idx),
            "w6b_minus_sk": float((b - c).mean()), "ci_w6b_minus_sk": ci_of(b - c, idx),
            "item_corr_w6": float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None,
            "share_items_equal_w6": float(np.mean(a == b)), "frac_items_pos_w6b": float(np.mean(b > 0))}


def rerun(a) -> int:
    from core.records import write_record
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT).resolve():
        raise C8ps1iRefused(f"--out {out} is not {s1.DATA / OUT}")
    t, pins = s1.BAR_TAU, s_sha()
    r6, rb, rk = (_pinned_S(out, x, pins) for x in (W6, W6B, SK))
    ok = bool(r6["pass"] and rb["pass"] and rk["pass"])
    body = {"design": DESIGN, "code": code_sha(), "tau": t, "pass": ok,
            "inputs": {x: pins[x] for x in (W6, W6B, SK)},
            "taus": {k: rerun_stats(r6["S"][W6][k], rb["S"][W6B][k], rk["S"][SK][k]) for k in r6["S"][W6]},
            "order_R": RERUN_R, "logs_258_264": _logs_beside([W6, W6B])}
    write_record(out / "rerun.json", body, require=(("taus",),))
    print(json.dumps({"pass": ok, **{k: round(v, 4) if isinstance(v, float) else v
                                     for k, v in body["taus"][t].items()}}))
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="c8ps1i")
    ap.add_argument("cmd", choices=("check", "arm-records", "s", "read", "rerun"))
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        check(a.arm)
        return 0
    if a.out is None:
        raise SystemExit("--out is required")
    return {"arm-records": arm_records, "s": s_read, "read": read, "rerun": rerun}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
