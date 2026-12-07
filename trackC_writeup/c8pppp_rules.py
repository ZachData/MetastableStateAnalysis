"""
trackC_writeup/c8pppp_rules.py — C8′ (p″), the dose curve at late timing, on the third data order
(`design-C8pppp.md`). Pure (no torch); pushed before any (p″) record.

**Statistic.** Per late arm and item, S_L = Σ_o E(288 + o) over o ∈ ``rp.OFFSETS`` (32, 48, 64, 96),
E = the arm's outside count minus BK_3's at the same step (`c8pop_rules.excess`). The late ladder:
BKL_3 1.5054, BKLd158_3 1.58, BKLd170_3 1.70 (BK_3, c = 1, has S ≡ 0).

**Presence** of one arm: S's `c8po_rules.sign_cell` per τ, ``over_tau`` across τ, then (p)'s run-noise
bar ``BAR`` at ``BAR_TAU``: present = "A above" and mean > BAR; below = "B above" and mean < −BAR; else
absent. A refused (diverged) arm is ``REFUSED`` and has no E.

**R_pp** on the two new arms' classes; **R_match**: BKd158_3's early S minus BKLd158_3's late S per item.
**Checks:** (n2)'s and (p)'s pinned readings re-derived (``n2_ok``, ``p_ok``, from the reader); the
dose landed (``dose_ok``, from the reader's logged losses); BKL_3 reads absent and BKd158_3 present.
"""
from __future__ import annotations

import hashlib
from typing import Mapping, Optional

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pm_rules as rm
from trackC_writeup import c8po_rules as ro
from trackC_writeup import c8pop_rules as rp
from trackC_writeup import c8pp_rules as rpp

TAUS = rp.TAUS
OFFSETS = rp.OFFSETS
#: the late arms on the third order, in dose order, with their factors over 289–304
LADDER = (("BKL_3", 1.5054), ("BKLd158_3", 1.58), ("BKLd170_3", 1.70))
NEW = ("BKLd158_3", "BKLd170_3")
EARLY_MATCH = "BKd158_3"          # (p)'s early arm at 1.58
KNOWN = {"BKL_3": "absent", EARLY_MATCH: "present"}
BAR, BAR_TAU = rpp.BAR, rpp.BAR_TAU

A, B, NS, MIXED = ro.A, ro.B, ro.NS, ro.MIXED
PRESENT, ABSENT, BELOW, REFUSED = "present", "absent", "below", "refused"
CHECK_FAILED = ro.CHECK_FAILED
P158 = "late rises with the overshoot's size: present from 1.58"
REF158 = "late at 1.58 diverged: not read"
SWITCH = "late switches on between 1.58 and 1.70"
FLAT = "late flat through 1.70 (no excess above one run's noise)"
FLAT_DIV = "late flat at 1.58; 1.70 diverged"
BELOW_TWIN = "late below its twin at a dose read"
M_A = "early above late at the same factor 1.58"
M_B = "late above early at the same factor 1.58"
M_NS = "early and late not separated at the same factor 1.58"


class C8ppppRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pppp_rules.py").read_bytes()).hexdigest()[:12]


def _check_E(E: Mapping[str, Mapping[str, np.ndarray]], arms, taus) -> None:
    missing = set(arms) - set(E)
    if missing:
        raise C8ppppRuleRefused(f"missing arms {sorted(missing)}")
    n = None
    for a in arms:
        for k in taus:
            e = np.asarray(E[a][k])
            if e.ndim != 2 or e.shape[1] != len(OFFSETS):
                raise C8ppppRuleRefused(f"{a} at {k}: excess of shape {e.shape}, not (items, {len(OFFSETS)})")
            if n is None:
                n = e.shape[0]
            elif e.shape[0] != n:
                raise C8ppppRuleRefused(f"{a} at {k}: {e.shape[0]} items, not {n}")


def s_of(E, arm: str, k: str) -> np.ndarray:
    return np.asarray(E[arm][k], float).sum(axis=1)


def presence_class(cell: str, mean_at_bar: float, bar: float = BAR) -> str:
    if cell == A and mean_at_bar > bar:
        return PRESENT
    if cell == B and mean_at_bar < -bar:
        return BELOW
    return ABSENT


def presence(E, arm: str, taus) -> dict:
    per = {k: ro.sign_cell(s_of(E, arm, k)) for k in taus}
    cell = ro.over_tau({k: v["cell"] for k, v in per.items()})
    m = per[BAR_TAU]["mean"]
    return {"per_tau": per, "cell": cell, "mean_at_bar": m, "class": presence_class(cell, m)}


def r_pp(ok: bool, c158: str, c170: str) -> str:
    if not ok:
        return CHECK_FAILED
    if c158 == PRESENT:
        return P158
    if c158 == REFUSED:
        return REF158
    if c170 == PRESENT:
        return SWITCH
    if (c158, c170) == (ABSENT, ABSENT):
        return FLAT
    if (c158, c170) == (ABSENT, REFUSED):
        return FLAT_DIV
    return BELOW_TWIN


def match(E, taus) -> dict:
    """Per item, early's S at 1.58 minus late's S at 1.58."""
    per = {k: ro.sign_cell(s_of(E, EARLY_MATCH, k) - s_of(E, "BKLd158_3", k)) for k in taus}
    return {"per_tau": per, "cell": ro.over_tau({k: v["cell"] for k, v in per.items()})}


def r_match(ok: bool, cell: Optional[str]) -> str:
    if not ok:
        return CHECK_FAILED
    if cell is None:
        return REF158
    return {A: M_A, B: M_B}.get(cell, M_NS)


def checks(E, n2_ok: bool, p_ok: bool, dose_ok: bool, taus) -> dict:
    known = {a: presence(E, a, taus)["class"] for a in KNOWN}
    ok = {"n2_reread": bool(n2_ok), "p_reread": bool(p_ok), "dose_landed": bool(dose_ok),
          "known_answers": all(known[a] == want for a, want in KNOWN.items())}
    return {"known": known, "checks": ok, "pass": all(ok.values())}


def beside(E, arms, taus) -> dict:
    """Described only: mean S with its CI, per-offset E, the +32 column and +64 + +96, per arm and τ."""
    j32 = OFFSETS.index(32)
    late = [OFFSETS.index(o) for o in (64, 96)]
    out = {}
    for a in arms:
        row = {}
        for k in taus:
            e = np.asarray(E[a][k], float)
            row[k] = {"S": {"mean": float(e.sum(axis=1).mean()), "ci": list(rm.boot_ci(e.sum(axis=1)))},
                      "per_offset": dict(zip((f"+{o}" for o in OFFSETS), e.mean(axis=0).tolist())),
                      "at_32": float(e[:, j32].mean()), "at_64_96": float(e[:, late].sum(axis=1).mean())}
        out[a] = row
    return out


def read(E, refused: Mapping[str, bool], n2_ok: bool, p_ok: bool, dose_ok: bool, taus) -> dict:
    """``E`` holds BKL_3, BKd158_3 and every new arm not refused; ``refused`` names each new arm."""
    if tuple(taus) != TAUS:
        raise C8ppppRuleRefused(f"τ {tuple(taus)}, not {TAUS}")
    if set(refused) != set(NEW):
        raise C8ppppRuleRefused(f"refused names {sorted(refused)}, not {sorted(NEW)}")
    read_new = tuple(a for a in NEW if not refused[a])
    if set(E) & {a for a in NEW if refused[a]}:
        raise C8ppppRuleRefused("a refused arm has records in E")
    arms = ("BKL_3", EARLY_MATCH) + read_new
    _check_E(E, arms, taus)
    chk = checks(E, n2_ok, p_ok, dose_ok, taus)
    pres = {a: (presence(E, a, taus) if a in read_new else {"class": REFUSED}) for a in NEW}
    m = match(E, taus) if "BKLd158_3" in read_new else None
    return {"checks": chk, "pass": chk["pass"], "offsets": list(OFFSETS), "bar": BAR, "bar_tau": BAR_TAU,
            "presence": pres, "match": m,
            "R_pp": r_pp(chk["pass"], pres["BKLd158_3"]["class"], pres["BKLd170_3"]["class"]),
            "R_match": r_match(chk["pass"], None if m is None else m["cell"]),
            "beside": beside(E, arms, taus)}
