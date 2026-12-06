"""
trackC_writeup/c8pn2_rules.py — C8′ (n2), (o″)'s excess-over-the-twin read on a **third data order**
(`design-C8pn2.md`). Pure (no torch); pushed before any (n2) record.

**Statistic** as (o′)/(o″) (`c8pop_rules`): E_arm(s) = count_arm(s) − count_twin(s),
D = Σ_o [E_A(256 + o) − E_B(288 + o)] over o ∈ ``rp.OFFSETS``, sign cell over τ. The third order's arms
are read under their recipes' names (BKup_3 → BKup, BKM_3 → BKM, BKL_3 → BKL), so (o′)'s functions
take their six states; BK_3's counts come in ``rq.BKR_STATES`` order (as BK_R's).

**R_n2** (``r_n2``): a check failed → descriptive; M_e3 "B above" → ``LATE``; M_e3 "A above" →
``THIRD``; else ``NOT_SHOWN``. **R_age_3**: (o′)'s R_age on BK_3.

**Checks** (``checks3``): BKup_3's excess at +32 "A above" at every τ; the planted null on
BKup_3 − BKL_3 (200 sign swaps, share separated ≤ ``rp.PLANT_MAX``); the identity raw = D − G_3.
"""
from __future__ import annotations

import hashlib
from typing import Mapping

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pm_rules as rm
from trackC_writeup import c8po_rules as ro
from trackC_writeup import c8pop_rules as rp
from trackC_writeup import c8popp_rules as rq

TAUS = rp.TAUS
#: the third order's arms → the recipe names (`c8pk_rules.BASE`) their six states are read under
NAME = {"BKup_3": "BKup", "BKM_3": "BKM", "BKL_3": "BKL"}
ARMS3 = tuple(NAME)
PAIR3 = ("BKM_3", "BKL_3")
#: beside: the M pair on each order, (o″)'s names
M_PAIRS = {"K": "M_e", "R": "M_eR", "3": "M_e3"}
#: beside: B_K↑'s recipe on the three orders
UP_ARMS = ("BKup", "BKR", "BKup_3")

A, B, NS, MIXED = ro.A, ro.B, ro.NS, ro.MIXED
CHECK_FAILED = ro.CHECK_FAILED
LATE = "late's excess above early's on the third order: the sign moves with the order"
THIRD = "early's excess over its twin above late's at matched offsets on a third data order"
NOT_SHOWN = "early's excess above late's not shown on the third order"


class C8pn2RuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pn2_rules.py").read_bytes()).hexdigest()[:12]


def as_recipes(C3) -> dict:
    """The third order's counts under their recipe names, each (items, 6) at the recipe's states."""
    missing = set(ARMS3) - set(C3)
    if missing:
        raise C8pn2RuleRefused(f"missing arms {sorted(missing)}")
    out = {}
    for a, n in NAME.items():
        for k, c in C3[a].items():
            if np.asarray(c).ndim != 2 or np.asarray(c).shape[1] != 6:
                raise C8pn2RuleRefused(f"{a} at {k}: counts of shape {np.asarray(c).shape}, not (items, 6)")
        out[n] = C3[a]
    return out


def d3(C3, CB3, k: str) -> np.ndarray:
    return rp.d_pair(as_recipes(C3), rq.bk_cols(CB3), "BKM", "BKL", k)


def g3(CB3, k: str) -> np.ndarray:
    return rp.g_age(rq.bk_cols(CB3), k)


def _pair(ds: Mapping[str, np.ndarray]) -> dict:
    per = {k: ro.sign_cell(d) for k, d in ds.items()}
    return {"per_tau": per, "cell": ro.over_tau({k: v["cell"] for k, v in per.items()})}


def checks3(C3, CB3, taus) -> dict:
    C, cb = as_recipes(C3), rq.bk_cols(CB3)
    j = rp.OFFSETS.index(rp.POS_OFFSET)
    pos = _pair({k: rp.excess(C, cb, "BKup", k)[:, j] for k in taus})
    plant = rq._planted(C, cb, "BKup", "BKL", taus)
    ident = all(np.array_equal(rp.raw_pair(C, "BKM", "BKL", k), rp.d_pair(C, cb, "BKM", "BKL", k) - rp.g_age(cb, k))
                for k in taus)
    ok = {"positive": pos["cell"] == A, "planted_null": plant["pass"], "identity": ident}
    return {"positive": pos, "planted_null": plant, "checks": ok, "pass": all(ok.values())}


def r_n2(ok: bool, cell: str) -> str:
    if not ok:
        return CHECK_FAILED
    if cell == B:
        return LATE
    if cell == A:
        return THIRD
    return NOT_SHOWN


def _ci(d) -> dict:
    d = np.asarray(d, float)
    return {"mean": float(d.mean()), "ci": list(rm.boot_ci(d))}


def beside(D: Mapping[str, Mapping[str, np.ndarray]], G: Mapping[str, Mapping[str, np.ndarray]],
           S_up: Mapping[str, Mapping[str, np.ndarray]], CB3, taus) -> dict:
    """Described only. D[order][τ]: per-item D of the M pair on each order ('K', 'R', '3'); G likewise
    (the age term on each twin); S_up[arm][τ]: per-item six-state S of B_K↑'s recipe on each order."""
    spread = {}
    for k in taus:
        m = {o: float(np.mean(D[o][k])) for o in M_PAIRS}
        v = np.array(list(m.values()))
        spread[k] = {"mean_D": m, "range": float(v.max() - v.min()), "sd": float(v.std(ddof=1)),
                     "K_minus_3": _ci(np.asarray(D["K"][k]) - D["3"][k]),
                     "R_minus_3": _ci(np.asarray(D["R"][k]) - D["3"][k])}
    age = {k: {o: float(np.mean(G[o][k])) for o in G} for k in taus}
    up = {}
    for k in taus:
        row = {}
        for i, a in enumerate(UP_ARMS):
            for b in UP_ARMS[i + 1:]:
                d = np.asarray(S_up[a][k], float) - np.asarray(S_up[b][k], float)
                row[f"{a}-{b}"] = {**_ci(d), "mean_abs": float(np.abs(d).mean())}
        up[k] = row
    bk3 = {"steps": list(rq.BKR_STATES), "mean": {k: np.asarray(CB3[k]).mean(axis=0).tolist() for k in taus}}
    return {"D_M_across_orders": spread, "G_across_twins": age, "up_recipe_spread": up, "bk_3_per_state": bk3}


def read(C3, CB3, taus) -> dict:
    if tuple(taus) != TAUS:
        raise C8pn2RuleRefused(f"τ {tuple(taus)}, not {TAUS}")
    chk = checks3(C3, CB3, taus)
    pair = _pair({k: d3(C3, CB3, k) for k in taus})
    age = _pair({k: g3(CB3, k) for k in taus})
    return {"checks": chk, "pass": chk["pass"], "offsets": list(rp.OFFSETS), "pair": {"M_e3": pair},
            "R_n2": r_n2(chk["pass"], pair["cell"]), "age_3": age, "R_age_3": rp.r_age(age["cell"])}
