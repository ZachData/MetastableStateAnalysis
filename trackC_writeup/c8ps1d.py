"""
trackC_writeup/c8ps1d.py — C8′ (s1′d): a re-run of BKd158_3 (1.58 over 257–272, order 3), patched as
(s1′c) patched BKM_3's (`design-C8ps1d.md`). U1: the re-run's check, its records and its S by (p)'s
path; U2: `c8ps1` through `c8ps1c`'s install with A = BKd158_3b. The rule ``r_home_d`` is pure (tested
in `tests/test_trackC_c8ps1d.py`).

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    O="$METS_DATA/trackC/c8p/2026-12-08-s1d"
    python -m trackC_writeup.c8ps1d check                     # CPU
    python -m trackC_writeup.c8ps1d rerun-records --out "$O/rerun"  # ≈ 5 GPU-min
    python -m trackC_writeup.c8ps1d s --out "$O/rerun"        # CPU → rerun/reading.json
    python -m trackC_writeup.c8ps1d ka --out "$O"             # then records --partition M P, L; read
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps1c as sc

ARM, BASE = "BKd158_3b", "BKd158_3"
HDD = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p")
A_ROOT = HDD / "s1d" / BASE
RERUN_OUT = "trackC/c8p/2026-12-08-s1d/rerun"
P_SHA = "39d72f9dc72f"                             # (p)'s reading: BKd158_3's pinned S
RERUN_SHA: Optional[str] = "6047d5c1cc97"                    # U1 S's reading, set after U1 S and before any hybrid
DESIGN = "trackC_writeup/design-C8ps1d.md"
STATES6 = (280, 288, 304, 320, 336, 352)            # (p)'s EARLY6, asserted against c8pp_train below
JOINT_DOSE = "the homes differ by dose (one re-run at each dose)"
JOINT_ARM = "the per-block homes are not stable across runs at this S"
JOINT_MIXED = "mixed"


class C8ps1dRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8ps1.py", "trackC_writeup/c8ps1b.py", "trackC_writeup/c8ps1bp.py",
              "trackC_writeup/c8ps1c.py", "trackC_writeup/c8ps1d.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- the rules (pure)

def replicates_d(side: int, ci_new: Sequence[float], x_m: float) -> bool:
    """BKd158_3b's ν CI excludes BKM_3's ν on the side opposite BKM_3's (BKd158_3's side)."""
    return ci_new[1] < x_m if side > 0 else ci_new[0] > x_m


def r_home_d(ok: bool, nu_new: Mapping[str, Tuple[float, Sequence[float]]],
             nu_m: Mapping[str, Tuple[float, Sequence[float]]], nu_d: Mapping[str, float]) -> dict:
    if set(nu_new) != set(nu_m) or not set(nu_m) <= set(nu_d):
        raise C8ps1dRefused(f"groups differ: {sorted(nu_new)} / {sorted(nu_m)} / {sorted(nu_d)}")
    D = sc.differing(nu_m, nu_d)
    rep = sorted(g for g, sd in D.items() if replicates_d(sd, nu_new[g][1], nu_m[g][0]))
    f = len(rep) / len(D) if D else None
    if not ok:
        label = s1.CHECK_FAILED
    elif not D:
        label = sc.NONE
    elif f >= sc.HI:
        label = sc.DOSE
    elif f <= sc.LO:
        label = sc.ARMS
    else:
        label = sc.PARTLY
    return {"R_home_d": label, "D": {g: D[g] for g in sorted(D)}, "replicate": rep,
            "not_replicate": sorted(set(D) - set(rep)), "k": len(rep), "f": f}


def joint(r_c: str, r_d: str) -> str:
    if s1.CHECK_FAILED in (r_c, r_d):
        return s1.CHECK_FAILED
    if r_c == sc.DOSE and r_d == sc.DOSE:
        return JOINT_DOSE
    if sc.ARMS in (r_c, r_d):
        return JOINT_ARM
    return JOINT_MIXED


# ---------------------------------------------------------------- U1: check, records, S

def _log(root: Path) -> dict:
    from trackC_writeup import c8pn2 as n2
    return n2._log(root)


def check(a=None) -> dict:
    from core import train_guard as tg
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8pop_twin as tw
    from trackC_writeup import c8pp_train as tp
    if tuple(tp.EARLY6) != STATES6:
        raise C8ps1dRefused(f"c8pp_train.EARLY6 is {tp.EARLY6}")
    b, o = A_ROOT, tp.ROOT / BASE
    if tg.refusal(b) is not None:
        raise C8ps1dRefused(f"the re-run was refused: {tg.refusal(b)}")
    for s in (256,) + STATES6:
        tg.check_readable(b, s)
    mb, mo = (json.loads((r / "meta.json").read_text()) for r in (b, o))
    diff = sorted(f for f in set(mb) | set(mo) if mb.get(f) != mo.get(f))
    if diff:
        raise C8ps1dRefused(f"the re-run's meta.json differs from {BASE}'s at {diff}")
    lb, lo = _log(b), _log(o)
    if sorted(lb) != list(range(257, tp.until(BASE) + 1)) or sorted(lb) != sorted(lo):
        raise C8ps1dRefused("the logs cover different updates")
    bad = [s for s in lb if not np.isclose(lb[s]["lr"], tp.rate(BASE, s) * cp.PEAK, rtol=1e-9, atol=0)]
    if bad:
        raise C8ps1dRefused(f"lr not 1.58 × peak over 257–272 and the peak elsewhere at {bad[:5]}")
    d0 = abs(lb[257]["loss"] - lo[257]["loss"])
    if d0 > tw.LOSS0_TOL:
        raise C8ps1dRefused(f"loss at 257 differs by {d0:.2e}")
    same = {s: (b / "ckpt" / f"step{s}" / "model.safetensors").read_bytes()
            == (o / "ckpt" / f"step{s}" / "model.safetensors").read_bytes() for s in (256, 288)}
    if not same[256] or same[288]:
        raise C8ps1dRefused(f"256 must be shared and 288 must differ: {same}")
    res = {"loss257_diff": d0, "meta_fields": len(mb), "updates": len(lb),
           "ckpt_identical": {str(k): v for k, v in same.items()}}
    print(json.dumps({"check": "pass", **res}))
    return res


def _check_rec(r: dict, s: int, item_sha: str, f: Path) -> None:
    from trackC_writeup import c8pn2 as n2
    if r.get("code") != n2.code_sha() or r.get("deps") != n2.deps() or r.get("arm") != ARM \
            or r.get("step") != s or r.get("item_sha") != item_sha \
            or Path(r.get("source", "")).resolve() != (A_ROOT / "ckpt" / f"step{s}").resolve():
        raise C8ps1dRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def records(a) -> int:
    """(p)'s `records` loop, unchanged but for the root and the label."""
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
        raise C8ps1dRefused("the library's val prefix is not the one U1c read")
    check()
    items = n2._items()
    torch, device, tok, cr = cm._setup()
    first = True
    for s in STATES6:
        todo = []
        for it in items:
            f = n2.rec_path(out, ARM, s, it.key)
            if f.exists():
                _check_rec(json.loads(f.read_text()), s, it.sha256, f)
            else:
                todo.append(it)
        if not todo:
            continue
        ck = A_ROOT / "ckpt" / f"step{s}"
        model = cr.load_local(ck, device)
        n_states = model.config.num_hidden_layers + 1
        for it in todo:
            rec = n2._record(model, tok, device, it, ARM, s, ck, n_states)
            f = n2.rec_path(out, ARM, s, it.key)
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec) + "\n")  # json-writer: one forward pass's raw record, read back by s
            os.replace(tmp, f)
            if first:
                print(f"first record populated: {ARM} {s} {it.key} n {rec['n']} e1c[0] {rec['e1c'][0]:.6f}",
                      flush=True)
                first = False
        del model
        torch.cuda.empty_cache()
    return 0


def _counts(out: Path, arm: str, root: Path, items, taus, checker) -> dict:
    """`c8pp.counts_new`'s count for one arm: per-state outside counts (items, 6)."""
    from core.metrics import energy_violation_severity
    from trackC_writeup import c8pk_rules as pk
    from trackC_writeup import c8pn2 as n2
    c = {k: np.zeros((len(items), len(STATES6)), int) for k in taus}
    for j, it in enumerate(items):
        for i, s in enumerate(STATES6):
            f = n2.rec_path(out, arm, s, it.key)
            r = json.loads(f.read_text())
            checker(r, s, it, f)
            for k in taus:
                vio = np.zeros((1, len(r["e1c"]) - 1), int)
                for layer in energy_violation_severity(list(r["e1c"]), rel_tol=float(k))["violation_layers"]:
                    vio[0, layer - 1] = 1
                c[k][j, i] = int(pk.outside_count(vio)[0])
    return c


def s_read(a) -> int:
    """U1 S: BKd158_3b's S by (p)'s path, after the same path reproduces (p)'s pinned S for BKd158_3."""
    from core import library
    from core.records import write_record
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    from trackC_writeup import c8pop_rules as rp
    from trackC_writeup import c8popp_rules as rq
    from trackC_writeup import c8pp as pp
    from trackC_writeup import c8pp_rules as rpp
    out = Path(a.out).resolve()
    chk = check()
    items = library.load("val", rn.K, context="C8′ (s1′d) S")
    taus = list(rpp.TAUS)
    C3, CB3, n2_ok, _ = pp.n2_reread(items, taus)
    cb = rq.bk_cols(CB3)
    p_out = s1.DATA / "trackC/c8p/2026-12-06-p"
    pinned = co._pinned(str((p_out / "reading.json").relative_to(s1.DATA)), P_SHA)
    Cb = _counts(p_out, BASE, pp.arm_root(BASE), items, taus,
                 lambda r, s, it, f: pp._check_rec(r, BASE, s, it.sha256, f))
    Cn = _counts(out, ARM, A_ROOT, items, taus, lambda r, s, it, f: _check_rec(r, s, it.sha256, f))
    S = {}
    for arm, c in ((BASE, Cb), (ARM, Cn)):
        E = {arm: {k: rp.excess({"BKM": c}, cb, "BKM", k) for k in taus}}
        S[arm] = {k: rpp.s_of(E, arm, k).tolist() for k in taus}
    base_ok = all(S[BASE][k] == pinned["S"][BASE][k] for k in taus)
    ok = bool(n2_ok and base_ok)
    body = {"design": DESIGN, "code": code_sha(), "what": "U1 S: BKd158_3b's S by (p)'s path",
            "check": chk, "checks": {"n2_reread": bool(n2_ok), "S_base_equals_p": base_ok}, "pass": ok,
            "split": "val", "k": rn.K, "gated": taus, "S": {ARM: S[ARM]},
            "S_mean": {arm: {k: float(np.mean(S[arm][k])) for k in taus} for arm in S}}
    write_record(out / "reading.json", body, require=(("S",),),
                 allow_constant={"check": "identical starts give 0 at 257"})
    print(json.dumps({"pass": ok, "checks": body["checks"]}))
    return 0 if ok else 1


# ---------------------------------------------------------------- U2: the patching

def stored(arm: str, s: int, key: str) -> dict:
    from trackC_writeup import c8pn2 as n2
    if arm == ARM:
        return json.loads(n2.rec_path(s1.DATA / RERUN_OUT, arm, s, key).read_text())
    if arm == s1.TWIN:
        return json.loads(n2.rec_path(s1.N2_OUT, arm, s, key).read_text())
    raise s1.C8ps1Refused(f"stored records for {arm}")


def install() -> None:
    if RERUN_SHA is None:
        raise C8ps1dRefused("U1 S's reading is not pinned yet (RERUN_SHA)")
    sc.install()
    s1.ARM = ARM
    s1.A_ROOT = A_ROOT
    s1.P_OUT = s1.DATA / RERUN_OUT
    s1.P_READING_SHA = RERUN_SHA
    s1.code_sha = code_sha
    s1.stored = stored


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import sys
    args = list(argv) if argv is not None else sys.argv[1:]
    if args and args[0] in ("check", "rerun-records", "s"):
        ap = argparse.ArgumentParser(prog="c8ps1d")
        ap.add_argument("cmd")
        ap.add_argument("--out")
        a = ap.parse_args(args)
        if a.cmd == "check":
            check()
            return 0
        return {"rerun-records": records, "s": s_read}[a.cmd](a)
    install()
    rc = s1.main(args)
    if rc == 0 and args and args[0] == "read":
        from core.records import write_record
        out = Path(args[args.index("--out") + 1]).resolve()
        f = out / "reading.json"
        body = {k: v for k, v in json.loads(f.read_text()).items() if k != "_populated"}
        nu_new, nu_m, nu_d, ok = sc.home_inputs(body)
        hd = r_home_d(ok, nu_new, nu_m, nu_d)
        c_f = s1.DATA / "trackC/c8p/2026-12-08-s1c/reading.json"
        r_c = json.loads(c_f.read_text())["home"]["R_home"] if c_f.exists() else None
        body.update(design=DESIGN, s1_design=body.get("design"), arm=ARM, pinned_S=RERUN_SHA,
                    home_d={"tau": s1.BAR_TAU, **hd},
                    joint={"R_home_s1c": r_c, "s1c_reading_sha": hashlib.sha256(c_f.read_bytes()).hexdigest()[:12]
                           if c_f.exists() else None,
                           "label": joint(r_c, hd["R_home_d"]) if r_c else None})
        write_record(f, body, require=(("partitions",), ("home_d",)),
                     allow_constant={"checks": "every check is True when it passes"})
        print(json.dumps({"home_d": body["home_d"], "joint": body["joint"]}))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
