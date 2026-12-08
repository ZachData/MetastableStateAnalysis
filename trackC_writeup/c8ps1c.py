"""
trackC_writeup/c8ps1c.py — C8′ (s1′c): (s1′b)'s weight patching on BKM_3's re-run BKM_3b
(`design-C8ps1c.md`): is the difference between BKM_3's and BKd158_3's homes the dose's or the arm's?
Runs `c8ps1` unchanged through `c8ps1b.install()` with A = BKM_3b (`c8p/pearly/BKM_3`, (p⁵)), B = BK_3,
and P's builder check inside check 1. The rule ``r_home`` is pure (tested in
`tests/test_trackC_c8ps1c.py`). The code hash in every record is that of `c8ps1.py`, `c8ps1b.py`,
`c8ps1bp.py` and this file together.

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    python -m trackC_writeup.c8ps1c ka --out "$METS_DATA/trackC/c8p/2026-12-08-s1c"
    python -m trackC_writeup.c8ps1c records --out … --partition M P      # GPU
    python -m trackC_writeup.c8ps1c records --out … --partition L        # GPU
    python -m trackC_writeup.c8ps1c read --out …                         # CPU
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

from trackA_force.a1a import REPO
from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps1b as sb

ARM = "BKM_3b"                                      # (p⁵)'s label for BKM_3's re-run
A_ROOT = s1.HDD / "pearly" / "BKM_3"
PEARLY = "trackC/c8p/2026-12-07-pearly"             # (p⁵): BKM_3b's records and pinned S
PEARLY_SHA = "d1da4ace88f3"
S1B = ("trackC/c8p/2026-12-07-s1b/reading.json", "71e9ec48abeb")     # BKM_3, (s1′b)
S1 = ("trackC/c8p/2026-12-07-s1/reading.json", "73227cbe6dc3")       # BKd158_3, (s1): P_L
S1P = ("trackC/c8p/2026-12-07-s1/p/reading.json", "5da9351c7e52")    # BKd158_3, (s1′a): P
DESIGN = "trackC_writeup/design-C8ps1c.md"
HOME_PARTS = ("L", "P")                             # E counted once, in P_L
DOSE, ARMS, PARTLY = "the dose's", "the arm's", "partly the dose's"
NONE = "no difference to attribute"
HI, LO = 0.8, 0.2
_builder_s1 = s1.builder_check


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8ps1.py", "trackC_writeup/c8ps1b.py", "trackC_writeup/c8ps1bp.py",
              "trackC_writeup/c8ps1c.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def stored(arm: str, s: int, key: str) -> dict:
    """BKM_3b's stored records are (p⁵)'s; BK_3's are (n2)'s."""
    from trackC_writeup import c8pn2 as n2
    if arm == ARM:
        return json.loads(n2.rec_path(s1.DATA / PEARLY, arm, s, key).read_text())
    if arm == s1.TWIN:
        return json.loads(n2.rec_path(s1.N2_OUT, arm, s, key).read_text())
    raise s1.C8ps1Refused(f"stored records for {arm}")


def builder_check(A: Mapping, B: Mapping, b: Optional[int] = None) -> dict:
    """(s1)'s check 1, then P's (`c8ps1bp.check_state`): refuse unless M0 … M5 cover the MLPs exactly."""
    from trackC_writeup import c8ps1bp as bp
    res = _builder_s1(A, B, b)
    p = bp.check_state(A, B)
    if not (p["covers_exactly"] and p["n_in_all_equals_in_mlp"] == p["n_entries"]):
        raise s1.C8ps1Refused(f"partition P's builder check: {p}")
    res["partitions"]["P"] = p
    return res


def install() -> None:
    """(s1′b)'s install, then A = BKM_3b. Idempotent; `c8ps1` reads these globals at call time."""
    sb.install()
    s1.ARM = ARM
    s1.A_ROOT = A_ROOT
    s1.P_OUT = s1.DATA / PEARLY
    s1.P_READING_SHA = PEARLY_SHA
    s1.code_sha = code_sha
    s1.stored = stored
    s1.builder_check = builder_check


# ---------------------------------------------------------------- R_home (pure)

def differing(nu_m: Mapping[str, Tuple[float, Sequence[float]]], nu_d: Mapping[str, float]) -> Dict[str, int]:
    """D: the groups where BKM_3's ν CI excludes BKd158_3's ν, each with its side (+1 above, −1 below)."""
    out = {}
    for g, (nu, ci) in nu_m.items():
        x = nu_d[g]
        if x < ci[0] or x > ci[1]:
            out[g] = 1 if nu > x else -1
    return out


def replicates(side: int, ci_new: Sequence[float], x: float) -> bool:
    """BKM_3b's ν CI excludes BKd158_3's ν on BKM_3's side."""
    return ci_new[0] > x if side > 0 else ci_new[1] < x


def r_home(ok: bool, nu_new: Mapping[str, Tuple[float, Sequence[float]]],
           nu_m: Mapping[str, Tuple[float, Sequence[float]]], nu_d: Mapping[str, float]) -> dict:
    if set(nu_new) != set(nu_m) or not set(nu_m) <= set(nu_d):
        raise s1.C8ps1Refused(f"groups differ: {sorted(nu_new)} / {sorted(nu_m)} / {sorted(nu_d)}")
    D = differing(nu_m, nu_d)
    rep = sorted(g for g, sd in D.items() if replicates(sd, nu_new[g][1], nu_d[g]))
    f = len(rep) / len(D) if D else None
    if not ok:
        label = s1.CHECK_FAILED
    elif not D:
        label = NONE
    elif f >= HI:
        label = DOSE
    elif f <= LO:
        label = ARMS
    else:
        label = PARTLY
    return {"R_home": label, "D": {g: D[g] for g in sorted(D)}, "replicate": rep,
            "not_replicate": sorted(set(D) - set(rep)), "k": len(rep), "f": f}


def _nu(shares: Mapping[str, Mapping[str, object]], ci: bool = True) -> dict:
    return {g: ((float(v["nu"]), [float(x) for x in v["nu_ci"]]) if ci else float(v["nu"]))
            for g, v in shares.items()}


def home_inputs(new: Mapping) -> tuple:
    """(nu_new, nu_m, nu_d, ok) from this reading and the three pinned ones, over P_L and P (E once)."""
    from trackC_writeup import c8po as co
    rb, r1, r1p = (co._pinned(*x) for x in (S1B, S1, S1P))
    t = s1.BAR_TAU
    nu_new = {**_nu(new["partitions"]["L"]["shares"][t]), **_nu(new["partitions"]["P"]["shares"][t])}
    nu_m = {**_nu(rb["partitions"]["L"]["shares"][t]), **_nu(rb["partitions"]["P"]["shares"][t])}
    nu_d = {**_nu(r1["partitions"]["L"]["shares"][t], ci=False), **_nu(r1p["P_MLP"]["shares"][t], ci=False)}
    ok = bool(new["pass"] and rb["pass"] and r1["pass"] and r1p["pass"])
    return nu_new, nu_m, nu_d, ok


def main(argv: Optional[Sequence[str]] = None) -> int:
    install()
    rc = s1.main(argv)
    args = list(argv) if argv is not None else __import__("sys").argv[1:]
    if rc == 0 and args and args[0] == "read":
        from core.records import write_record
        out = Path(args[args.index("--out") + 1]).resolve()
        f = out / "reading.json"
        body = {k: v for k, v in json.loads(f.read_text()).items() if k != "_populated"}
        nu_new, nu_m, nu_d, ok = home_inputs(body)
        body.update(design=DESIGN, s1_design=body.get("design"), arm=ARM, pinned_S=PEARLY_SHA,
                    home={"inputs": {"s1b": S1B[1], "s1": S1[1], "s1p": S1P[1]}, "tau": s1.BAR_TAU,
                          **r_home(ok, nu_new, nu_m, nu_d)})
        write_record(f, body, require=(("partitions",), ("home",)),
                     allow_constant={"checks": "every check is True when it passes"})
        print(json.dumps({"home": body["home"]}))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
