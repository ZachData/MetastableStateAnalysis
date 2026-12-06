"""
trackC_writeup/c8popp_rules.py — C8′ (o″), (o′)'s excess-over-the-twin read on both data orders
(`design-C8popp.md`; STATE Blocked 225 (c), Claude's on the user's delegation). Pure (no torch);
pushed before any BK_R record.

**Statistic** as (o′) (`c8pop_rules`): E_arm(s) = count_arm(s) − count_twin(s), D = Σ_o [E_A(256 + o) −
E_B(288 + o)] over o ∈ ``rp.OFFSETS``, sign cell over τ. The twin is B_K on B_K↑'s order and BK_R
on BKR's. BK_R's counts come in ``BKR_STATES`` order; the rule reads its ``rp.BK_STATES`` columns.

**R_o″** (``r_opp``), in order: a check failed → descriptive; any of the four pairs "B above" →
``LATE``; all four "A above" → ``BOTH``; BKR's two only → ``R_ONLY``; B_K↑'s two only → ``KUP_ONLY``;
else ``NOT_SHOWN``. **R_age_R**: (o′)'s R_age on BK_R.

**Checks:** on each order, the positive control (B_K↑ or BKR, excess at +32 "A above" at every τ),
the planted null (its D against the late arm, 200 sign swaps, share separated ≤ ``rp.PLANT_MAX``) and
the identity raw = D − G.
"""
from __future__ import annotations

import hashlib
from typing import Mapping

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8po_rules as ro
from trackC_writeup import c8pop_rules as rp

#: BK_R's saves (`c8popp_train.SAVES`): every state the early or the late arms hold
BKR_STATES = (280, 288, 304, 312, 320, 336, 352, 368, 384)
TAUS = rp.TAUS
ORDERS = {"K": {"pairs": {"M_e": ("BKM", "BKL"), "X_e": ("BKX", "BKL")}, "pos": "BKup"},
          "R": {"pairs": {"M_eR": ("BKM_R", "BKL_R"), "X_eR": ("BKX_R", "BKL_R")}, "pos": "BKR"}}
ARMS_K = rp.ARMS
ARMS_R = ("BKR", "BKM_R", "BKX_R", "BKL_R")
OFFSETS6 = (24, 32, 48, 64, 80, 96)                 # beside, BKR's order only (BK_R holds 312 and 368)

A, B, NS, MIXED = ro.A, ro.B, ro.NS, ro.MIXED
CHECK_FAILED = ro.CHECK_FAILED
LATE = "late's excess over its twin above early's in at least one pair"
BOTH = "early's excess over its twin above late's at matched offsets on both data orders"
R_ONLY = "early's excess above late's on BKR's order only"
KUP_ONLY = "early's excess above late's on B_K↑'s order only"
NOT_SHOWN = "early's excess above late's not shown on both orders"


class C8poppRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8popp_rules.py").read_bytes()).hexdigest()[:12]


def bk_cols(CBR) -> dict:
    """BK_R's counts restricted to (o′)'s ``rp.BK_STATES`` columns, so (o′)'s functions read them."""
    out = {}
    for k, c in CBR.items():
        c = np.asarray(c)
        if c.ndim != 2 or c.shape[1] != len(BKR_STATES):
            raise C8poppRuleRefused(f"BK_R at {k}: counts of shape {c.shape}, not (items, {len(BKR_STATES)})")
        out[k] = c[:, [BKR_STATES.index(s) for s in rp.BK_STATES]]
    return out


def _pair(ds: Mapping[str, np.ndarray]) -> dict:
    per = {k: ro.sign_cell(d) for k, d in ds.items()}
    return {"per_tau": per, "cell": ro.over_tau({k: v["cell"] for k, v in per.items()})}


def _planted(C, CB, a, b, taus) -> dict:
    rng = np.random.default_rng(rp.SEED_PLANT)
    out = {}
    for k in taus:
        d = rp.d_pair(C, CB, a, b, k)
        sep = 0
        for i in range(rp.N_PLANT):
            s = rng.integers(0, 2, len(d)) * 2 - 1
            sep += ro.sign_cell(s * d, rp.N_FLIP_PLANT, seed=1000 + i, n_boot=0)["cell"] != NS
        out[k] = sep / rp.N_PLANT
    return {"share_separated": out, "pass": all(v <= rp.PLANT_MAX for v in out.values())}


def checks_order(C, CB, order: str, taus) -> dict:
    o = ORDERS[order]
    late = next(iter(o["pairs"].values()))[1]
    j = rp.OFFSETS.index(rp.POS_OFFSET)
    pos = _pair({k: rp.excess(C, CB, o["pos"], k)[:, j] for k in taus})
    plant = _planted(C, CB, o["pos"], late, taus)
    ident = all(np.array_equal(rp.raw_pair(C, a, b, k), rp.d_pair(C, CB, a, b, k) - rp.g_age(CB, k))
                for k in taus for a, b in o["pairs"].values())
    ok = {"positive": pos["cell"] == A, "planted_null": plant["pass"], "identity": ident}
    return {"positive": pos, "planted_null": plant, "checks": ok, "pass": all(ok.values())}


def r_opp(ok: bool, cells: Mapping[str, str]) -> str:
    if not ok:
        return CHECK_FAILED
    if any(v == B for v in cells.values()):
        return LATE
    kup = all(cells[n] == A for n in ORDERS["K"]["pairs"])
    bkr = all(cells[n] == A for n in ORDERS["R"]["pairs"])
    if kup and bkr:
        return BOTH
    if bkr:
        return R_ONLY
    if kup:
        return KUP_ONLY
    return NOT_SHOWN


def excess6(C, CBR, arm: str, k: str) -> np.ndarray:
    """Beside: (items, 6) excess over BK_R at all six of the arm's states (BKR's order)."""
    st = ro.steps(arm)
    c = np.asarray(C[arm][k]).astype(float)
    t = np.asarray(CBR[k])[:, [BKR_STATES.index(s) for s in st]]
    return c - t


def beside(C, CB, CBR, taus) -> dict:
    cb_r = bk_cols(CBR)
    per_arm = {a: {"steps": list(rp.arm_steps(a)),
                   "mean_excess": {k: rp.excess(C, cb_r, a, k).mean(axis=0).tolist() for k in taus}}
               for a in ARMS_R}
    six = {n: _pair({k: excess6(C, CBR, a, k).sum(axis=1) - excess6(C, CBR, b, k).sum(axis=1) for k in taus})
           for n, (a, b) in ORDERS["R"]["pairs"].items()}
    pooled = {}
    for (nk, (ak, bk)), (nr, (ar, br)) in zip(ORDERS["K"]["pairs"].items(), ORDERS["R"]["pairs"].items()):
        pooled[f"{nk}+{nr}"] = _pair({k: (rp.d_pair(C, CB, ak, bk, k) + rp.d_pair(C, cb_r, ar, br, k)) / 2
                                      for k in taus})
    g = {k: {"G": float(rp.g_age(CB, k).mean()), "G_R": float(rp.g_age(cb_r, k).mean())} for k in taus}
    bkr = {"steps": list(BKR_STATES), "mean": {k: np.asarray(CBR[k]).mean(axis=0).tolist() for k in taus}}
    return {"excess_per_offset_R": per_arm, "six_offset_D_R": six, "pooled_D": pooled, "G_vs_G_R": g,
            "bk_r_per_state": bkr}


def read(C, CB, CBR, taus) -> dict:
    missing = (set(ARMS_K) | set(ARMS_R)) - set(C)
    if missing:
        raise C8poppRuleRefused(f"missing arms {sorted(missing)}")
    if tuple(taus) != TAUS:
        raise C8poppRuleRefused(f"τ {tuple(taus)}, not {TAUS}")
    cb_r = bk_cols(CBR)
    twin = {"K": CB, "R": cb_r}
    chk = {o: checks_order(C, twin[o], o, taus) for o in ORDERS}
    ok = all(v["pass"] for v in chk.values())
    pairs = {n: _pair({k: rp.d_pair(C, twin[o], a, b, k) for k in taus})
             for o in ORDERS for n, (a, b) in ORDERS[o]["pairs"].items()}
    age_r = _pair({k: rp.g_age(cb_r, k) for k in taus})
    ropp = r_opp(ok, {n: v["cell"] for n, v in pairs.items()})
    return {"checks": {o: v for o, v in chk.items()}, "pass": ok, "offsets": list(rp.OFFSETS),
            "pairs": pairs, "R_opp": ropp, "age_R": age_r, "R_age_R": rp.r_age(age_r["cell"]),
            "beside": beside(C, CB, CBR, taus)}
