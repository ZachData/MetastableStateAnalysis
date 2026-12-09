"""
trackC_writeup/c8ps1f.py — C8′ (s1′f): dose against excess size in the homes (`design-C8ps1f.md`).
X = BKd158h_R (1.58 over 257–264, `c8p/s1f/BKd158h_R`, `c8ps1f_train.py`) and, for (s1′g)
(`design-C8ps1g.md`), X′ = BKd158q_R (1.58 over 257–260, `c8p/s1g`, `c8ps1g_train.py`), on order R,
patched against the twin B = BK_R by `c8ps1` unchanged through `c8ps1c.install()` (P_M, P, P_L).
U1: the arm's check, its records, its S and **the size gate**; U2: X's patching (only if the gate passes);
U3: R_size, against (s1′e)'s two order-R arms. The rules ``gate``, ``second_span`` and ``r_size`` are
pure (tested in `tests/test_trackC_c8ps1f.py`, with the design's planted dose/size calibration). The
code hash in every hybrid is that of `c8ps1.py`, `c8ps1b.py`, `c8ps1bp.py`, `c8ps1c.py` and this file.

**The cache guard** (CodeRabbit on #475): `c8ps1`'s hybrid cache is keyed by code and b*, not the
arm. Before any U2 command this wrapper refuses unless ``--out``'s last component is the arm, and
unless every hybrid already under it names this arm and twin.

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    A=BKd158q_R; O="$METS_DATA/trackC/c8p/2026-12-09-s1g"      # X: BKd158h_R, 2026-12-09-s1f
    python -m trackC_writeup.c8ps1f check --arm $A                          # CPU
    python -m trackC_writeup.c8ps1f arm-records --arm $A --out "$O/arm"     # ≈ 5 GPU-min
    python -m trackC_writeup.c8ps1f s --arm $A --out "$O/s/$A"              # CPU: S and the gate; pin it
    python -m trackC_writeup.c8ps1f --arm $A ka --out "$O/$A"               # then records --partition M P, L; read
    python -m trackC_writeup.c8ps1f size --arm $A --out "$O"                # CPU, after the arm's read
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps1c as sc
from trackC_writeup import c8ps1e as se

#: X = BKd158h_R ((s1′f)); X′ = BKd158q_R ((s1′g), `design-C8ps1g.md`, 1.58 over 257–260), each with its
#: own trainer, records directory and design; only X's gate may name a further span
#: (s1′h)'s BKd158w5_R, w6, w7 (`design-C8ps1h.md`, 1.58 over 5, 6, 7 updates; its bisection names which run)
H3 = ("BKd158w5_R", "BKd158w6_R", "BKd158w7_R", "BKd158w6b_R")   # w6b: w6 re-run (#476 review 2)
#: (s2⁸)'s BKd158sk_R (`design-C8ps2h.md`: 1.58 at 257–260 and 262), read by `c8ps2h.py`, never patched
SK = "BKd158sk_R"
ARMS = ("BKd158h_R", "BKd158q_R") + H3 + (SK,)
TRAINER = {"BKd158h_R": "c8ps1f_train", "BKd158q_R": "c8ps1g_train", **{a: "c8ps1h_train" for a in H3},
           SK: "c8ps2h_train"}
OUTS = {"BKd158h_R": "trackC/c8p/2026-12-09-s1f", "BKd158q_R": "trackC/c8p/2026-12-09-s1g",
        **{a: "trackC/c8p/2026-12-09-s1h" for a in H3}, SK: "trackC/c8p/2026-12-09-s2h"}
DESIGNS = {"BKd158h_R": "trackC_writeup/design-C8ps1f.md", "BKd158q_R": "trackC_writeup/design-C8ps1g.md",
           **{a: "trackC_writeup/design-C8ps1h.md" for a in H3}, SK: "trackC_writeup/design-C8ps2h.md"}
TWIN = "BK_R"
BASE_M, BASE_D = "BKM_R", "BKd158_R"      # (s1′e)'s order-R arms: 1.4227 / 16 and 1.58 / 16
HDD = s1.HDD
ROOTS = {"BKd158h_R": HDD / "s1f" / "BKd158h_R", "BKd158q_R": HDD / "s1g" / "BKd158q_R",
         **{a: HDD / "s1h" / a for a in H3}, SK: HDD / "s2h" / SK, **se.ROOTS}
RECS = {**{a: OUTS[a] + "/arm" for a in ARMS}, **se.RECS}
PINS = REPO / "trackC_writeup/c8ps1f_pins.py"
S1E = se.OUT
#: (s1′e)'s pinned readings: each order-R arm's U1 S, its patching reading, and home.json
S1E_S = {BASE_M: (S1E + "/s/BKM_R/reading.json", "63f02a9a0ba9"),
         BASE_D: (S1E + "/s/BKd158_R/reading.json", "16f711d6f82b")}
S1E_READ = {BASE_M: (S1E + "/BKM_R/reading.json", "9f98d3434afe"),
            BASE_D: (S1E + "/BKd158_R/reading.json", "ab0c393fe464")}
S1E_HOME = (S1E + "/home.json", "15a0855cae53")
STATES6 = se.STATES6
#: X's meta.json must equal BKM_R's in these; "window" and "factor" are X's own
SAME_META = tuple(f for f in se.SAME_META if f != "window")
GATE = (0.75, 1.5)                        # × S_BKM_R, revised before any of X's records (#476 finding 1)
SPAN_X, SPAN_D = 8, 16
SPAN_OK = (1, 15)
HI_F, LO_F = 0.6, 0.2
#: the 7 groups of D_R that cleared (s1′e)'s bar by more than 0.012 (beside only)
THIN = ("B0", "B2", "M0", "M4")
DOSE_S = "the dose's"
SIZE_S = "the size's or the window's"
NOT_SEP = "not separated"
NOT_MATCHED = "not size-matched"


class C8ps1fRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8ps1.py", "trackC_writeup/c8ps1b.py", "trackC_writeup/c8ps1bp.py",
              "trackC_writeup/c8ps1c.py", "trackC_writeup/c8ps1f.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def s_out(arm: str) -> str:
    return OUTS[arm] + "/s/" + arm


def _trainer(arm: str):
    import importlib
    if arm not in ARMS:
        raise C8ps1fRefused(f"arm {arm}")
    return importlib.import_module(f"trackC_writeup.{TRAINER[arm]}")


def s_sha() -> Dict[str, Optional[str]]:
    import importlib
    from trackC_writeup import c8ps1f_pins as pins
    return {arm: importlib.reload(pins).S_SHA.get(arm) for arm in ARMS}


# ---------------------------------------------------------------- the rules (pure)

def gate(S_x: float, S_m: float) -> dict:
    """X is size-matched if S_X ∈ [0.75, 1.5] × S_BKM_R."""
    lo, hi = GATE[0] * S_m, GATE[1] * S_m
    return {"S_X": S_x, "S_M": S_m, "lo": lo, "hi": hi, "matched": bool(lo <= S_x <= hi)}


def second_span(S_x: float, S_m: float, S_d: float, span_x: int = SPAN_X, span_d: int = SPAN_D) -> dict:
    """The one second arm's span: ln S linear in span through (span_x, S_X) and (span_d, S_D), solved
    for S_M and rounded. None (close at "not size-matched") if S_X ≥ S_D, if S_X ≤ 0 (no log; not in
    the design's text, the only case it leaves open), or if the span falls outside 1–15."""
    if S_x >= S_d:
        return {"span": None, "exact": None, "why": f"S_X {S_x} ≥ S_D {S_d}"}
    if S_x <= 0:
        return {"span": None, "exact": None, "why": f"S_X {S_x} ≤ 0: ln S undefined"}
    exact = span_x + (math.log(S_m) - math.log(S_x)) * (span_d - span_x) / (math.log(S_d) - math.log(S_x))
    span = int(round(exact))
    if not SPAN_OK[0] <= span <= SPAN_OK[1]:
        return {"span": None, "exact": exact, "why": f"span {span} outside {SPAN_OK[0]}–{SPAN_OK[1]}"}
    return {"span": span, "exact": exact, "why": None}


def weight(S_x: float, S_m: float, S_d: float) -> float:
    """w = ln(S_X / S_M) / ln(S_D / S_M): where X's size sits between BKM_R's and BKd158_R's, in ln S."""
    return math.log(S_x / S_m) / math.log(S_d / S_m)


def place(side: int, ci_x: Sequence[float], nu_d: float, nu_s: float) -> str:
    """X on one group of D_R: 'dose', 'size', 'between' or 'neither'. With side +1 (ν_M > ν_D, so ν_S
    lies above ν_D), the size point is excluded toward BKd158_R if hi < ν_S, the dose point toward the
    size point if lo > ν_D; side −1 is the mirror."""
    lo, hi = float(ci_x[0]), float(ci_x[1])
    if side > 0:
        ex_s, ex_d = hi < nu_s, lo > nu_d
    else:
        ex_s, ex_d = lo > nu_s, hi < nu_d
    if ex_s and ex_d:
        return "between"
    return "dose" if ex_s else "size" if ex_d else "neither"


def r_size(ok: bool, matched: bool, nu_m: Mapping[str, Tuple[float, Sequence[float]]],
           nu_d: Mapping[str, Tuple[float, Sequence[float]]], nu_x: Mapping[str, Tuple[float, Sequence[float]]],
           S_x: float, S_m: float, S_d: float) -> dict:
    """R_size (the design's table). G over D_R: the groups where BKM_R's ν CI excludes BKd158_R's ν
    point, side σ_G = sign(ν_M − ν_D). ν_S = ν_M + w (ν_D − ν_M)."""
    groups = set(nu_m)
    if set(nu_d) != groups or set(nu_x) != groups:
        raise C8ps1fRefused(f"groups differ: {sorted(nu_m)} / {sorted(nu_d)} / {sorted(nu_x)}")
    DR = sc.differing(nu_m, {g: v[0] for g, v in nu_d.items()})
    w = weight(S_x, S_m, S_d) if S_x > 0 else None
    where, nu_s = {}, {}
    for g, sd in DR.items():
        nm, nd = nu_m[g][0], nu_d[g][0]
        nu_s[g] = nm + w * (nd - nm) if w is not None else None
        where[g] = place(sd, nu_x[g][1], nd, nu_s[g]) if w is not None else None
    k = {c: sorted(g for g, v in where.items() if v == c) for c in ("dose", "size", "between", "neither")}
    n = len(DR)
    f_d = len(k["dose"]) / n if n else None
    f_s = len(k["size"]) / n if n else None
    if not ok:
        label = s1.CHECK_FAILED
    elif not matched:
        label = NOT_MATCHED
    elif not n:
        label = sc.NONE
    elif f_d >= HI_F and f_s <= LO_F:
        label = DOSE_S
    elif f_s >= HI_F and f_d <= LO_F:
        label = SIZE_S
    else:
        label = NOT_SEP
    thick = [g for g in DR if g not in THIN]
    return {"R_size": label, "w": w, "D_R": {g: DR[g] for g in sorted(DR)}, "nu_S": {g: nu_s[g] for g in sorted(nu_s)},
            "where": {g: where[g] for g in sorted(where)}, **{f"k_{c}": len(v) for c, v in k.items()},
            "groups": k, "f_d": f_d, "f_s": f_s,
            "beside": {"thick7": {c: sorted(g for g in thick if where[g] == c) for c in k}}}


# ---------------------------------------------------------------- U1: X's check, records, S, gate

def check(arm: str = ARMS[0]) -> dict:
    """X against BKM_R: the recipe's fields equal but the window, X's window 257–264 and factor 1.58,
    the logs cover 257–352, the lr is 1.58 × peak over the window and the peak elsewhere, the loss at
    257 equal (both start from A0's 256), 256 shared, 288 different."""
    from core import train_guard as tg
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8pop_twin as tw
    tf = _trainer(arm)
    if arm not in tf.ARMS:
        raise C8ps1fRefused(f"arm {arm} is not {TRAINER[arm]}'s")
    if tuple(tf.EARLY6) != STATES6:
        raise C8ps1fRefused(f"{TRAINER[arm]}.EARLY6 is {tf.EARLY6}")
    b, o = ROOTS[arm], ROOTS[BASE_M]
    if tg.refusal(b) is not None:
        raise C8ps1fRefused(f"{arm} was refused: {tg.refusal(b)}")
    if not (b / "done.json").exists():
        raise C8ps1fRefused(f"{arm} has no done.json")
    for s in (256,) + STATES6:
        tg.check_readable(b, s)
    mb, mo = (json.loads((r / "meta.json").read_text()) for r in (b, o))
    diff = [f for f in SAME_META if mb.get(f) != mo.get(f)]
    win = [tf.FROM + 1, tf.FROM + tf.SPAN[arm]]
    if diff or float(mb.get("factor", -1)) != tf.FACTOR[arm] or mb.get("recipe_of") != BASE_M \
            or mb.get("window") != win:
        raise C8ps1fRefused(f"{arm}'s meta.json differs from BKM_R's at {diff}, or factor {mb.get('factor')}, "
                            f"window {mb.get('window')}")
    lb, lo = se._log(b), se._log(o)
    if sorted(lb) != list(range(257, tf.until(arm) + 1)) or sorted(lb) != sorted(lo):
        raise C8ps1fRefused("the logs cover different updates")
    bad = [s for s in lb if not np.isclose(lb[s]["lr"], tf.rate(arm, s) * cp.PEAK, rtol=1e-9, atol=0)]
    if bad:
        raise C8ps1fRefused(f"lr not {tf.FACTOR[arm]} × peak over {win} and the peak elsewhere at {bad[:5]}")
    d0 = abs(lb[257]["loss"] - lo[257]["loss"])
    if d0 > tw.LOSS0_TOL:
        raise C8ps1fRefused(f"loss at 257 differs by {d0:.2e}")
    same = {s: (b / "ckpt" / f"step{s}" / "model.safetensors").read_bytes()
            == (o / "ckpt" / f"step{s}" / "model.safetensors").read_bytes() for s in (256, 288)}
    if not same[256] or same[288]:
        raise C8ps1fRefused(f"256 must be shared and 288 must differ: {same}")
    res = {"arm": arm, "loss257_diff": d0, "meta_fields_equal": list(SAME_META), "window": win,
           "updates": len(lb), "ckpt_identical": {str(k): v for k, v in same.items()}}
    print(json.dumps({"check": "pass", **res}))
    return res


def _check_rec(r: dict, arm: str, s: int, item_sha: str, f: Path) -> None:
    from trackC_writeup import c8pn2 as n2
    if r.get("code") != n2.code_sha() or r.get("deps") != n2.deps() or r.get("arm") != arm \
            or r.get("step") != s or r.get("item_sha") != item_sha \
            or Path(r.get("source", "")).resolve() != (ROOTS[arm] / "ckpt" / f"step{s}").resolve():
        raise C8ps1fRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def arm_records(a) -> int:
    """(s1′e)'s `arm-records` loop ((p)'s, (n2)'s producer), for X."""
    from core import library
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn2 as n2
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    from trackC_writeup import c8pp as pp
    arm = a.arm
    if arm not in ARMS:
        raise C8ps1fRefused(f"arm-records needs --arm {'|'.join(ARMS)}")
    out = Path(a.out).resolve()
    pp._ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ps1fRefused("the library's val prefix is not the one U1c read")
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


def s_read(a) -> int:
    """U1 S and the gate: X's S against BK_R by `c8ps1`'s count. Self-checks: the same count
    reproduces (p)'s pinned S for BKd158_3 and (s1′e)'s pinned S for BKM_R and BKd158_R."""
    from core.records import write_record
    from trackC_writeup import c8po as co
    arm = a.arm
    if arm not in ARMS:
        raise C8ps1fRefused(f"arm {arm}")
    out = Path(a.out).resolve()
    f0 = out / "reading.json"
    if f0.exists() and hashlib.sha256(f0.read_bytes()).hexdigest()[:12] == s_sha().get(arm):
        raise C8ps1fRefused(f"{f0} is {arm}'s pinned S reading: write a re-run to another --out "
                            "(CodeRabbit on #476)")
    chk = check(arm)
    items = s1._items()
    from trackC_writeup import c8pn2 as n2
    for s in s1.STATES:                       # the arm's raw records: its code, producers, checkpoint, item
        for it in items:
            f = n2.rec_path(s1.DATA / RECS[arm], arm, s, it.key)
            _check_rec(json.loads(f.read_text()), arm, s, it.sha256, f)
    taus = list(s1.TAUS)
    pinned_p = co._pinned(*se.P_S)
    c3 = {x: se.counts(s1.DATA / ("trackC/c8p/2026-12-06-p" if x == "BKd158_3" else "trackC/c8p/2026-12-06-n2"),
                       x, items) for x in ("BKd158_3", "BK_3")}
    checks = {"S_BKd158_3_equals_p": all((c3["BKd158_3"][k] - c3["BK_3"][k]).sum(axis=1).tolist()
                                         == pinned_p["S"]["BKd158_3"][k] for k in taus)}
    cb = se.counts(s1.DATA / RECS[TWIN], TWIN, items)
    S, S_mean = {}, {}
    for x in (BASE_M, BASE_D, arm):
        cx = counts(x, items)
        S[x] = {k: (cx[k] - cb[k]).sum(axis=1).tolist() for k in taus}
        S_mean[x] = {k: float(np.mean(S[x][k])) for k in taus}
    for x in (BASE_M, BASE_D):
        pin = co._pinned(*S1E_S[x])
        checks[f"S_{x}_equals_s1e"] = all(S[x][k] == pin["S"][x][k] for k in taus)
    ok = bool(all(checks.values()))
    t = s1.BAR_TAU
    g = gate(S_mean[arm][t], S_mean[BASE_M][t])
    if g["matched"]:
        nxt = None
    elif arm == ARMS[0]:
        nxt = second_span(S_mean[arm][t], S_mean[BASE_M][t], S_mean[BASE_D][t])
    else:
        nxt = {"span": None, "exact": None, "why": f"no span rule here ({DESIGNS[arm]})"}
    e = {k: np.asarray(S[arm][k]) for k in taus}
    body = {"design": DESIGNS[arm], "code": code_sha(), "what": f"U1 S: {arm}'s S over BK_R, and the size gate",
            "arm": arm, "check": chk, "checks": checks, "pass": ok, "split": "val", "k": len(items),
            "gated": taus, "states": list(s1.STATES), "S": {arm: S[arm]}, "S_mean": S_mean,
            "gate": {**g, "tau": t, "second_arm": nxt},
            "S_sd": {k: float(e[k].std(ddof=1)) for k in taus}}
    if any(len(v) != len(items) for v in S[arm].values()):
        raise C8ps1fRefused(f"{arm}'s S: not one value per item")
    write_record(out / "reading.json", body, require=(("S",),),
                 allow_constant={"check": "identical starts give 0 at 257", "checks": "True when they pass",
                                 "S": "an arm with no excess at every item is a result (lengths checked)",
                                 "S_sd": "0 when S is constant"})
    print(json.dumps({"pass": ok, "checks": checks, "S_mean": {x: round(v[t], 4) for x, v in S_mean.items()},
                      "gate": body["gate"]}))
    return 0 if ok else 1


def counts(arm: str, items) -> dict:
    return se.counts(s1.DATA / RECS[arm], arm, items)


# ---------------------------------------------------------------- U2: the patching, with the cache guard

def stored(arm: str, s: int, key: str) -> dict:
    from trackC_writeup import c8pn2 as n2
    if arm not in (s1.ARM, TWIN) or arm not in RECS:
        raise s1.C8ps1Refused(f"stored records for {arm}")
    return json.loads(n2.rec_path(s1.DATA / RECS[arm], arm, s, key).read_text())


def guard_cache(out: Path, arm: str) -> int:
    """Refuse unless ``out`` is ``<O>/<arm>`` and every hybrid under it names ``arm`` and BK_R."""
    out = Path(out).resolve()
    if out.name != arm:
        raise C8ps1fRefused(f"--out {out} must end in the arm's name {arm}")
    n = 0
    for f in sorted((out / "records").rglob("step*.json")) if (out / "records").exists() else ():
        r = json.loads(f.read_text())
        if r.get("arm") != arm or r.get("twin") != TWIN:
            raise C8ps1fRefused(f"{f}: a hybrid of arm {r.get('arm')}, twin {r.get('twin')} under {arm}'s --out")
        n += 1
    ka = out / "ka.json"
    if ka.exists():
        arms = {r.get("arm") for r in json.loads(ka.read_text()).get("rows", [])}
        if arms != {arm, TWIN}:
            raise C8ps1fRefused(f"{ka} is the known answer of {sorted(map(str, arms))}, not {arm} and {TWIN}: "
                                "run ka again here (CodeRabbit on #476)")
    return n


def install(arm: str) -> None:
    """(s1′c)'s install (P, P's builder check), then A = ``arm``, B = BK_R. Idempotent."""
    if arm not in ARMS:
        raise C8ps1fRefused(f"arm {arm}")
    pin = s_sha().get(arm)
    if pin is None:
        raise C8ps1fRefused(f"{arm}'s U1 S reading is not pinned yet ({PINS.name})")
    sc.install()
    s1.ARM, s1.TWIN = arm, TWIN
    s1.A_ROOT, s1.B_ROOT = ROOTS[arm], ROOTS[TWIN]
    s1.P_OUT = s1.DATA / s_out(arm)
    s1.P_READING_SHA = pin
    s1.code_sha = code_sha
    s1.stored = stored


def gate_passed(arm: str) -> bool:
    """X's pinned U1 S reading says size-matched and its checks passed."""
    from trackC_writeup import c8po as co
    r = co._pinned(f"{s_out(arm)}/reading.json", s_sha()[arm])
    return bool(r["pass"] and r["gate"]["matched"])


# ---------------------------------------------------------------- U3: R_size

def size(a) -> int:
    from core.records import write_record
    from trackC_writeup import c8po as co
    out = Path(a.out).resolve()
    t = s1.BAR_TAU
    arm = a.arm
    if arm not in ARMS:
        raise C8ps1fRefused(f"size needs --arm {'|'.join(ARMS)}")
    rx_raw = (out / arm / "reading.json").read_bytes()      # hashed and parsed from the same bytes
    rx = json.loads(rx_raw)
    if rx.get("arm") != arm or rx.get("twin") != TWIN or rx.get("code") != code_sha() \
            or rx.get("pinned_S") != s_sha()[arm]:
        raise C8ps1fRefused(f"{arm}'s reading: arm {rx.get('arm')}, twin {rx.get('twin')}, code {rx.get('code')}")
    rs = co._pinned(f"{s_out(arm)}/reading.json", s_sha()[arm])
    rd = {x: co._pinned(*S1E_READ[x]) for x in (BASE_M, BASE_D)}
    hm = co._pinned(*S1E_HOME)
    nu = {x: {**se._nu(r["partitions"]["L"]["shares"][t]), **se._nu(r["partitions"]["P"]["shares"][t])}
          for x, r in {**rd, arm: rx}.items()}
    Sm = {x: rs["S_mean"][x][t] for x in (BASE_M, BASE_D, arm)}
    ok = bool(rx["pass"] and rs["pass"] and all(r["pass"] for r in rd.values()) and hm["pass"])
    res = r_size(ok, bool(rs["gate"]["matched"]), nu[BASE_M], nu[BASE_D], nu[arm], Sm[arm], Sm[BASE_M], Sm[BASE_D])
    if res["D_R"] != hm["beside"]["D_R"]:
        raise C8ps1fRefused(f"D_R {res['D_R']} is not (s1′e)'s {hm['beside']['D_R']}")
    body = {"design": DESIGNS[arm], "code": code_sha(), "tau": t, "pass": ok, "arm": arm,
            "inputs": {**{f"s1e_{x}": S1E_READ[x][1] for x in S1E_READ}, "s1e_home": S1E_HOME[1],
                       "S": s_sha()[arm],
                       arm: hashlib.sha256(rx_raw).hexdigest()[:12]},
            "S_mean": Sm, **res,
            "nu": {x: {g: v[0] for g, v in sorted(n.items())} for x, n in nu.items()},
            "nu_ci_x": {g: v[1] for g, v in sorted(nu[arm].items())},
            "R_loc": {x: {p: r["partitions"][p]["R_loc"] for p in r["partitions"]} for x, r in {**rd, arm: rx}.items()},
            "per_transition_A": {x: r["partitions"]["L"]["per_transition"]["A"] for x, r in {**rd, arm: rx}.items()}}
    write_record(out / "size.json", body, require=(("D_R",),),
                 allow_constant={"inputs": "hashes", "pass": "one boolean"})
    print(json.dumps({k: body[k] for k in ("R_size", "w", "where", "k_dose", "k_size", "k_between", "k_neither",
                                           "f_d", "f_s", "beside", "R_loc", "S_mean")}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import sys
    args = list(argv) if argv is not None else sys.argv[1:]
    if args and args[0] in ("check", "arm-records", "s", "size"):
        ap = argparse.ArgumentParser(prog="c8ps1f")
        ap.add_argument("cmd")
        ap.add_argument("--out")
        ap.add_argument("--arm")
        a = ap.parse_args(args)
        if a.cmd == "check":
            check(a.arm or ARMS[0])
            return 0
        return {"arm-records": arm_records, "s": s_read, "size": size}[a.cmd](a)
    if len(args) < 2 or args[0] != "--arm":
        raise C8ps1fRefused("U2 needs --arm " + "|".join(ARMS) + " first")
    arm, rest = args[1], args[2:]
    install(arm)
    if not gate_passed(arm):
        raise C8ps1fRefused(f"{arm} did not pass the size gate: no patching (design-C8ps1f.md)")
    if rest.count("--out") != 1 or any(x.startswith("--out=") for x in rest):
        raise C8ps1fRefused("U2 needs exactly one --out (as a separate argument)")
    guard_cache(Path(rest[rest.index("--out") + 1]), arm)
    rc = s1.main(rest)
    if rc == 0 and rest and rest[0] == "read":
        from core.records import write_record
        out = Path(rest[rest.index("--out") + 1]).resolve()
        f = out / "reading.json"
        body = {k: v for k, v in json.loads(f.read_text()).items() if k != "_populated"}
        body.update(design=DESIGNS[arm], s1_design=body.get("design"), arm=arm, twin=TWIN, pinned_S=s_sha()[arm])
        write_record(f, body, require=(("partitions",),),
                     allow_constant={"checks": "every check is True when it passes"})
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
