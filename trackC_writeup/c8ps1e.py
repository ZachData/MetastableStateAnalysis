"""
trackC_writeup/c8ps1e.py — C8′ (s1′e): the doses' homes on another data order (`design-C8ps1e.md`).
On BKR's order (order R): A = BKM_R (1.4227 over 257–272, `c8p/n1/BKM_R`) and A = BKd158_R (1.58,
`c8p/s1e/BKd158_R`, trained by `c8ps1e_train.py`), each patched against the twin B = BK_R
(`c8p/opp/BK_R`) by `c8ps1` unchanged through `c8ps1c.install()` (P_M, P, P_L; P's builder inside
check 1). U1: the new arm's check, its records, both arms' S; U2: the patching, one arm per process;
U3: R_home_e, against order 3's difference. The rule ``r_home_e`` is pure (tested in
`tests/test_trackC_c8ps1e.py`). The code hash in every hybrid is that of `c8ps1.py`, `c8ps1b.py`,
`c8ps1bp.py`, `c8ps1c.py` and this file together.

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    O="$METS_DATA/trackC/c8p/2026-12-08-s1e"
    python -m trackC_writeup.c8ps1e check                                   # CPU
    python -m trackC_writeup.c8ps1e arm-records --out "$O/arm"              # ≈ 5 GPU-min
    python -m trackC_writeup.c8ps1e s --arm BKM_R --out "$O/s/BKM_R"        # CPU → its reading.json, pinned
    python -m trackC_writeup.c8ps1e --arm BKM_R ka --out "$O/BKM_R"         # then records --partition M P, L; read
    python -m trackC_writeup.c8ps1e home --out "$O"                         # CPU, after both arms' reads
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps1c as sc

ARMS = ("BKM_R", "BKd158_R")
NEW = "BKd158_R"
TWIN = "BK_R"
HDD = s1.HDD
ROOTS = {"BKM_R": HDD / "n1" / "BKM_R", "BKd158_R": HDD / "s1e" / "BKd158_R", "BK_R": HDD / "opp" / "BK_R"}
OUT = "trackC/c8p/2026-12-08-s1e"
#: whose stored records (c8pn2.rec_path layout) each arm's are
RECS = {"BKM_R": "trackC/c8p/2026-12-02-n1", "BKd158_R": OUT + "/arm", "BK_R": "trackC/c8p/2026-12-06-opp"}
S_OUT = OUT + "/s"
#: each arm's U1 S reading, set in `c8ps1e_pins.py` after its U1 S and before any of its hybrids; a
#: module outside ``code_sha``, so pinning the second arm leaves the first arm's hybrids' hash unchanged
PINS = REPO / "trackC_writeup/c8ps1e_pins.py"


def s_sha() -> Dict[str, Optional[str]]:
    import importlib
    from trackC_writeup import c8ps1e_pins as pins
    return {arm: importlib.reload(pins).S_SHA.get(arm) for arm in ARMS}
P_S = ("trackC/c8p/2026-12-06-p/reading.json", "39d72f9dc72f")       # (p): BKd158_3's pinned S
OPP = ("trackC/c8p/2026-12-06-opp/reading.json", "2f9c56a91189")     # (o″): BKM_R's excess over BK_R
DESIGN = "trackC_writeup/design-C8ps1e.md"
STATES6 = (280, 288, 304, 320, 336, 352)
SAME_META = ("init", "seed_order", "perm_sha256", "window", "until", "saves", "n_micro", "compile", "attn",
             "amp", "tf32", "device", "torch", "transformers")
DOSE_E = "the dose's on both orders"
ORDER_E = "order 3's, not the dose's"
PARTLY_E = "partly the dose's on both orders"


class C8ps1eRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8ps1.py", "trackC_writeup/c8ps1b.py", "trackC_writeup/c8ps1bp.py",
              "trackC_writeup/c8ps1c.py", "trackC_writeup/c8ps1e.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- the rule (pure)

def r_home_e(ok: bool, nu_mr: Mapping[str, Tuple[float, Sequence[float]]],
             nu_dr: Mapping[str, Tuple[float, Sequence[float]]],
             nu_m3: Mapping[str, Tuple[float, Sequence[float]]], nu_d3: Mapping[str, float]) -> dict:
    """D3: the groups where BKM_3's ν CI excludes BKd158_3's ν (order 3's difference, with sides). G in
    D3 replicates on order R if BKM_R's ν CI excludes BKd158_R's ν point on G's side: the bar that
    defined D3, applied to order R's pair. Beside: D_R by the same bar, the groups reversed, and the
    mirrored count (BKd158_R's CI excludes BKM_R's point on the side opposite G's)."""
    groups = set(nu_m3)
    if set(nu_mr) != groups or set(nu_dr) != groups or not groups <= set(nu_d3):
        raise C8ps1eRefused(f"groups differ: {sorted(nu_mr)} / {sorted(nu_dr)} / {sorted(nu_m3)} / {sorted(nu_d3)}")
    D3 = sc.differing(nu_m3, nu_d3)
    rep = sorted(g for g, sd in D3.items() if sc.replicates(sd, nu_mr[g][1], nu_dr[g][0]))
    f = len(rep) / len(D3) if D3 else None
    if not ok:
        label = s1.CHECK_FAILED
    elif not D3:
        label = sc.NONE
    elif f >= sc.HI:
        label = DOSE_E
    elif f <= sc.LO:
        label = ORDER_E
    else:
        label = PARTLY_E
    DR = sc.differing(nu_mr, {g: v[0] for g, v in nu_dr.items()})
    mirrored = sorted(g for g, sd in D3.items() if (nu_dr[g][1][1] < nu_mr[g][0] if sd > 0
                                                     else nu_dr[g][1][0] > nu_mr[g][0]))
    return {"R_home_e": label, "D3": {g: D3[g] for g in sorted(D3)}, "replicate": rep,
            "not_replicate": sorted(set(D3) - set(rep)), "k": len(rep), "f": f,
            "beside": {"D_R": {g: DR[g] for g in sorted(DR)},
                       "reversed": sorted(g for g in D3 if g in DR and DR[g] != D3[g]),
                       "new_on_R": sorted(set(DR) - set(D3)), "mirrored_replicate": mirrored}}


# ---------------------------------------------------------------- U1: the new arm's check, records, S

def _log(root: Path) -> dict:
    from trackC_writeup import c8pn2 as n2
    return n2._log(root)


def check(a=None) -> dict:
    """BKd158_R against BKM_R: the recipe's fields equal, the logs cover 257–352, the lr is 1.58 × peak
    over 257–272 and the peak after, the loss at 257 equal (both start from A0's 256), 256 shared."""
    from core import train_guard as tg
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8pop_twin as tw
    from trackC_writeup import c8ps1e_train as te
    if tuple(te.EARLY6) != STATES6:
        raise C8ps1eRefused(f"c8ps1e_train.EARLY6 is {te.EARLY6}")
    b, o = ROOTS[NEW], ROOTS["BKM_R"]
    if tg.refusal(b) is not None:
        raise C8ps1eRefused(f"{NEW} was refused: {tg.refusal(b)}")
    for s in (256,) + STATES6:
        tg.check_readable(b, s)
    mb, mo = (json.loads((r / "meta.json").read_text()) for r in (b, o))
    diff = [f for f in SAME_META if mb.get(f) != mo.get(f)]
    if diff or float(mb.get("factor", -1)) != te.FACTOR[NEW] or mb.get("recipe_of") != "BKM_R":
        raise C8ps1eRefused(f"{NEW}'s meta.json differs from BKM_R's at {diff}, or factor {mb.get('factor')}")
    lb, lo = _log(b), _log(o)
    if sorted(lb) != list(range(257, te.until(NEW) + 1)) or sorted(lb) != sorted(lo):
        raise C8ps1eRefused("the logs cover different updates")
    bad = [s for s in lb if not np.isclose(lb[s]["lr"], te.rate(NEW, s) * cp.PEAK, rtol=1e-9, atol=0)]
    if bad:
        raise C8ps1eRefused(f"lr not 1.58 × peak over 257–272 and the peak elsewhere at {bad[:5]}")
    d0 = abs(lb[257]["loss"] - lo[257]["loss"])
    if d0 > tw.LOSS0_TOL:
        raise C8ps1eRefused(f"loss at 257 differs by {d0:.2e}")
    same = {s: (b / "ckpt" / f"step{s}" / "model.safetensors").read_bytes()
            == (o / "ckpt" / f"step{s}" / "model.safetensors").read_bytes() for s in (256, 288)}
    if not same[256] or same[288]:
        raise C8ps1eRefused(f"256 must be shared and 288 must differ: {same}")
    res = {"loss257_diff": d0, "meta_fields_equal": list(SAME_META), "updates": len(lb),
           "ckpt_identical": {str(k): v for k, v in same.items()}}
    print(json.dumps({"check": "pass", **res}))
    return res


def _check_rec(r: dict, s: int, item_sha: str, f: Path) -> None:
    from trackC_writeup import c8pn2 as n2
    if r.get("code") != n2.code_sha() or r.get("deps") != n2.deps() or r.get("arm") != NEW \
            or r.get("step") != s or r.get("item_sha") != item_sha \
            or Path(r.get("source", "")).resolve() != (ROOTS[NEW] / "ckpt" / f"step{s}").resolve():
        raise C8ps1eRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def arm_records(a) -> int:
    """(s1′d)'s `rerun-records` loop ((p)'s, (n2)'s producer), for BKd158_R."""
    from core import library
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn2 as n2
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    from trackC_writeup import c8pp as pp
    out = Path(a.out).resolve()
    pp._ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ps1eRefused("the library's val prefix is not the one U1c read")
    check()
    items = n2._items()
    torch, device, tok, cr = cm._setup()
    first = True
    for s in STATES6:
        todo = []
        for it in items:
            f = n2.rec_path(out, NEW, s, it.key)
            if f.exists():
                _check_rec(json.loads(f.read_text()), s, it.sha256, f)
            else:
                todo.append(it)
        if not todo:
            continue
        ck = ROOTS[NEW] / "ckpt" / f"step{s}"
        model = cr.load_local(ck, device)
        n_states = model.config.num_hidden_layers + 1
        for it in todo:
            rec = n2._record(model, tok, device, it, NEW, s, ck, n_states)
            f = n2.rec_path(out, NEW, s, it.key)
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec) + "\n")  # json-writer: one forward pass's raw record, read back by s
            os.replace(tmp, f)
            if first:
                print(f"first record populated: {NEW} {s} {it.key} n {rec['n']} e1c[0] {rec['e1c'][0]:.6f}",
                      flush=True)
                first = False
        del model
        torch.cuda.empty_cache()
    return 0


def _stored_at(base: Path, arm: str, s: int, it) -> dict:
    from trackC_writeup import c8pn2 as n2
    r = json.loads(n2.rec_path(base, arm, s, it.key).read_text())
    if r.get("arm") != arm or r.get("step") != s or r.get("item_sha") != it.sha256:
        raise C8ps1eRefused(f"stored record {arm} {s} {it.key}: another arm, step or item")
    return r


def counts(base: Path, arm: str, items, taus=s1.TAUS) -> dict:
    """(items, 4) outside counts at (s1)'s STATES by `c8ps1.count_of`, the count `c8ps1.read` re-derives."""
    c = {k: np.zeros((len(items), len(s1.STATES)), int) for k in taus}
    for j, it in enumerate(items):
        for i, s in enumerate(s1.STATES):
            r = _stored_at(base, arm, s, it)
            for k in taus:
                c[k][j, i] = s1.count_of(r["e1c"], k)
    return c


def s_read(a) -> int:
    """U1 S: one arm's S against BK_R, by `c8ps1`'s count; the same count must reproduce (p)'s pinned
    S for BKd158_3 against BK_3, and BKM_R's per-state mean excess must equal (o″)'s (BKM_R's run; for
    BKd158_R the arm's `check` must pass instead)."""
    from core.records import write_record
    from trackC_writeup import c8po as co
    arm = a.arm
    if arm not in ARMS:
        raise C8ps1eRefused(f"arm {arm}")
    out = Path(a.out).resolve()
    chk = check() if arm == NEW else None
    items = s1._items()
    taus = list(s1.TAUS)
    pinned_p, opp = co._pinned(*P_S), co._pinned(*OPP)
    c3 = {arm: counts(s1.DATA / ("trackC/c8p/2026-12-06-p" if arm == "BKd158_3" else "trackC/c8p/2026-12-06-n2"),
                      arm, items) for arm in ("BKd158_3", "BK_3")}
    p_ok = all((c3["BKd158_3"][k] - c3["BK_3"][k]).sum(axis=1).tolist() == pinned_p["S"]["BKd158_3"][k]
               for k in taus)
    cb = counts(s1.DATA / RECS[TWIN], TWIN, items)
    ca = counts(s1.DATA / RECS[arm], arm, items)
    e = {k: ca[k] - cb[k] for k in taus}
    S = {arm: {k: e[k].sum(axis=1).tolist() for k in taus}}
    per_state = {arm: {k: e[k].mean(axis=0).tolist() for k in taus}}
    checks = {"S_BKd158_3_equals_p": bool(p_ok)}
    if arm == "BKM_R":
        want = opp["beside"]["excess_per_offset_R"]["BKM_R"]
        checks["BKM_R_equals_opp"] = bool(want["steps"] == list(s1.STATES) and all(
            np.allclose(per_state["BKM_R"][k], want["mean_excess"][k], rtol=0, atol=1e-12) for k in taus))
    ok = bool(all(checks.values()))
    body = {"design": DESIGN, "code": code_sha(), "what": f"U1 S: {arm}'s S over BK_R", "arm": arm,
            "check": chk, "checks": checks, "pass": ok, "split": "val", "k": len(items), "gated": taus,
            "states": list(s1.STATES), "S": S, "S_mean": {arm: {k: float(np.mean(S[arm][k])) for k in taus}},
            "per_state_mean": per_state}
    write_record(out / "reading.json", body, require=(("S",),),
                 allow_constant={"check": "identical starts give 0 at 257", "checks": "True when they pass"})
    print(json.dumps({"pass": ok, "checks": body["checks"],
                      "S_mean": {a: round(v[s1.BAR_TAU], 3) for a, v in body["S_mean"].items()}}))
    return 0 if ok else 1


# ---------------------------------------------------------------- U2: the patching, one arm per process

def stored(arm: str, s: int, key: str) -> dict:
    from trackC_writeup import c8pn2 as n2
    if arm not in (s1.ARM, TWIN) or arm not in RECS:
        raise s1.C8ps1Refused(f"stored records for {arm}")
    return json.loads(n2.rec_path(s1.DATA / RECS[arm], arm, s, key).read_text())


def install(arm: str) -> None:
    """(s1′c)'s install (P, P's builder check), then A = ``arm``, B = BK_R. Idempotent."""
    if arm not in ARMS:
        raise C8ps1eRefused(f"arm {arm}")
    pin = s_sha().get(arm)
    if pin is None:
        raise C8ps1eRefused(f"{arm}'s U1 S reading is not pinned yet ({PINS.name})")
    sc.install()
    s1.ARM, s1.TWIN = arm, TWIN
    s1.A_ROOT, s1.B_ROOT = ROOTS[arm], ROOTS[TWIN]
    s1.P_OUT = s1.DATA / S_OUT / arm
    s1.P_READING_SHA = pin
    s1.code_sha = code_sha
    s1.stored = stored


# ---------------------------------------------------------------- U3: R_home_e

def _nu(shares, ci: bool = True) -> dict:
    return sc._nu(shares, ci)


def home(a) -> int:
    from core.records import write_record
    from trackC_writeup import c8po as co
    out = Path(a.out).resolve()
    t = s1.BAR_TAU
    rd = {arm: json.loads((out / arm / "reading.json").read_text()) for arm in ARMS}
    for arm, r in rd.items():
        if r.get("arm") != arm or r.get("twin") != TWIN or r.get("code") != code_sha() \
                or r.get("pinned_S") != s_sha()[arm]:
            raise C8ps1eRefused(f"{arm}'s reading: arm {r.get('arm')}, twin {r.get('twin')}, code {r.get('code')}")
    nu_r = {arm: {**_nu(r["partitions"]["L"]["shares"][t]), **_nu(r["partitions"]["P"]["shares"][t])}
            for arm, r in rd.items()}
    rb, r1, r1p = (co._pinned(*x) for x in (sc.S1B, sc.S1, sc.S1P))
    nu_m3 = {**_nu(rb["partitions"]["L"]["shares"][t]), **_nu(rb["partitions"]["P"]["shares"][t])}
    nu_d3 = {**_nu(r1["partitions"]["L"]["shares"][t], ci=False), **_nu(r1p["P_MLP"]["shares"][t], ci=False)}
    ok = bool(all(r["pass"] for r in rd.values()) and rb["pass"] and r1["pass"] and r1p["pass"])
    res = r_home_e(ok, nu_r["BKM_R"], nu_r[NEW], nu_m3, nu_d3)
    r_loc = {arm: {p: r["partitions"][p]["R_loc"] for p in r["partitions"]} for arm, r in rd.items()}
    body = {"design": DESIGN, "code": code_sha(), "tau": t, "pass": ok,
            "inputs": {"s1b": sc.S1B[1], "s1": sc.S1[1], "s1p": sc.S1P[1],
                       **{arm: hashlib.sha256((out / arm / "reading.json").read_bytes()).hexdigest()[:12]
                          for arm in ARMS}},
            **res, "R_loc": r_loc,
            "order3_R_loc": {"BKM_3": {p: rb["partitions"][p]["R_loc"] for p in rb["partitions"]},
                             "BKd158_3": {"L": r1["partitions"]["L"]["R_loc"], "M": r1["partitions"]["M"]["R_loc"],
                                          "P": r1p["P_MLP"]["R_loc"]}},
            "per_transition_A": {arm: r["partitions"]["L"]["per_transition"]["A"] for arm, r in rd.items()},
            "S_A_mean": {arm: r["partitions"]["L"]["S_A_mean"][t] for arm, r in rd.items()}}
    write_record(out / "home.json", body, require=(("D3",),),
                 allow_constant={"inputs": "hashes", "pass": "one boolean"})
    print(json.dumps({k: body[k] for k in ("R_home_e", "D3", "replicate", "not_replicate", "k", "f", "beside",
                                           "R_loc", "order3_R_loc")}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import sys
    args = list(argv) if argv is not None else sys.argv[1:]
    if args and args[0] in ("check", "arm-records", "s", "home"):
        ap = argparse.ArgumentParser(prog="c8ps1e")
        ap.add_argument("cmd")
        ap.add_argument("--out")
        ap.add_argument("--arm")
        a = ap.parse_args(args)
        if a.cmd == "check":
            check()
            return 0
        return {"arm-records": arm_records, "s": s_read, "home": home}[a.cmd](a)
    if len(args) < 2 or args[0] != "--arm":
        raise C8ps1eRefused("U2 needs --arm BKM_R|BKd158_R first")
    arm, rest = args[1], args[2:]
    install(arm)
    rc = s1.main(rest)
    if rc == 0 and rest and rest[0] == "read":
        from core.records import write_record
        out = Path(rest[rest.index("--out") + 1]).resolve()
        f = out / "reading.json"
        body = {k: v for k, v in json.loads(f.read_text()).items() if k != "_populated"}
        body.update(design=DESIGN, s1_design=body.get("design"), arm=arm, twin=TWIN, pinned_S=s_sha()[arm])
        write_record(f, body, require=(("partitions",),),
                     allow_constant={"checks": "every check is True when it passes"})
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
