"""
trackC_writeup/c8pn_rules.py — C8′ (n1), the early-vs-late contrast on another data order (ROADMAP §8
C8′ (n); STATE Blocked 195 (b), the user's, 2026-12-02). Pure (no torch); pushed before any (n1)
record or checkpoint (`design-C8pn.md`).

**The question.** P-SCH12 (registered, falsified 2026-12-02) found early above late at BKL's size on
`test` by 0.8–1.3 violations per item, under the data-order bar R ≈ 2, and (m)'s item test is
conditional on each arm's one run. Does "early above late" come back when the three read arms are
re-trained on **another data order**? (n1) re-trains BKM, BKX and BKL from A0's 256 on BKR's
permutation (``c8pm_train.order()``, seed 1; the same rows, init, moments and rates), as BKM_R,
BKX_R, BKL_R, and reads both orders' contrasts on library ``val``'s first 256, where (m) recorded only
B_K↑, BKR, BKD, BKL (so M and X are read on `val` for the first time; `test` is not looked at again).

**Statistic, cells, R** are (m)'s, unchanged (`c8pm_rules`): S(p) per item and τ, d = S_A − S_B,
``pair_cell`` (mean, 95 % bootstrap CI, sign-flip p) against R, the larger of the two data-order
pairs' R (B_K↑ − BKR, BKD − BKR) on `val`; over τ strict (``over_tau``). U1's three checks
(positive control, planted null, R > 0) must pass again on these records.

**Pairs.** On B_K↑'s order: M = BKM − BKL, X = BKX − BKL. On BKR's order: M_R = BKM_R − BKL_R,
X_R = BKX_R − BKL_R. An order **shows early above late** when both its pairs are "A above" (either
kind) over τ; it **shows late above early** when either is "B above" (either kind).

**R_n** (``r_n``), checked in this order:

| condition | R_n |
|---|---|
| a check failed | "descriptive: a check failed, nothing is worded" |
| B_K↑'s order does not show early above late on `val` | "`val` does not reproduce early above late on B_K↑'s order; the other order is described only" |
| BKR's order shows late above early | "early above late on B_K↑'s order, late above early on BKR's: the sign is the order's" |
| BKR's order shows early above late | "early above late on both data orders" (+ ", beyond re-run spread on both" if all four are "A above, beyond") |
| exactly one of M_R, X_R is "A above" | "early above late on BKR's order on the {absolute / ratio} scale only" |
| otherwise (M_R, X_R not separated, or mixed) | "early above late on B_K↑'s order only: not reproduced on BKR's" |

**Beside, described, no label** (``beside``): per τ, the order-pooled contrast
(d_M + d_M_R) / 2 and (d_X + d_X_R) / 2 with its CI, and the order interaction d_M − d_M_R,
d_X − d_X_R (how far the contrast moves with the order); each next to R. And SZ_R = B_K↑'s recipe
is not re-trained here, so (m)'s size contrast has no BKR-order twin (not read).
"""
from __future__ import annotations

import hashlib
from typing import Mapping

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pk_rules as pk
from trackC_writeup import c8pm_rules as rm

#: (n1)'s re-trained arms → the arm whose recipe each copies (rate, factor, init), on BKR's order
TWIN = {"BKM_R": "BKM", "BKX_R": "BKX", "BKL_R": "BKL"}
ARMS_NEW = tuple(TWIN)
ARMS_REUSED = rm.ARMS_CAL                 # B_K↑, BKR, BKD, BKL: S from (m) U1c's calibration.json
ARMS_RECORD = ("BKM", "BKX") + ARMS_NEW   # recorded on `val` by (n1)
ARMS = ARMS_REUSED + ARMS_RECORD
PAIRS = {"M": ("BKM", "BKL"), "X": ("BKX", "BKL"), "M_R": ("BKM_R", "BKL_R"), "X_R": ("BKX_R", "BKL_R")}
K = rm.K_VAL
TAUS = rm.TAUS
#: (m) U1c's calibration record, the reused arms' S (status-C.md "C8′ (m) unit 1b")
U1C = "trackC/c8p/2026-12-01-m-u1c/calibration.json"
U1C_SHA = "e4211e9981d3"

CHECK_FAILED = "descriptive: a check failed, nothing is worded"
VAL_NOT = ("`val` does not reproduce early above late on B_K↑'s order; the other order is described "
           "only")
SIGN_ORDER = "early above late on B_K↑'s order, late above early on BKR's: the sign is the order's"
BOTH = "early above late on both data orders"
BOTH_BEYOND = BOTH + ", beyond re-run spread on both"
ONE_SCALE = "early above late on BKR's order on the {} scale only"
ONLY_KUP = "early above late on B_K↑'s order only: not reproduced on BKR's"


class C8pnRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pn_rules.py").read_bytes()).hexdigest()[:12]


def states(arm: str):
    """The six read states, as the twin's ((k)'s post-overshoot offsets)."""
    return pk.states(TWIN.get(arm, arm)) if arm != "BKR" else rm.states("BKR")


def shows(m: str, x: str) -> str:
    """'early', 'late' or 'neither' for one order's two over-τ cells."""
    if m in rm.B_ANY or x in rm.B_ANY:
        return "late"
    if m in rm.A_ANY and x in rm.A_ANY:
        return "early"
    return "neither"


def r_n(ok: bool, cells: Mapping[str, str]) -> str:
    if not ok:
        return CHECK_FAILED
    if shows(cells["M"], cells["X"]) != "early":
        return VAL_NOT
    o = shows(cells["M_R"], cells["X_R"])
    if o == "late":
        return SIGN_ORDER
    if o == "early":
        return BOTH_BEYOND if all(cells[k] == rm.A_BEYOND for k in PAIRS) else BOTH
    m_r, x_r = cells["M_R"] in rm.A_ANY, cells["X_R"] in rm.A_ANY
    if m_r != x_r:
        return ONE_SCALE.format("absolute" if m_r else "ratio")
    return ONLY_KUP


def _d(S, a, b, k) -> np.ndarray:
    return rm._d(S, a, b, k)


def beside(S, taus, Rs) -> dict:
    out = {}
    for name, (p, q) in (("M", ("M", "M_R")), ("X", ("X", "X_R"))):
        per = {}
        for k in taus:
            d1, d2 = _d(S, *PAIRS[p], k), _d(S, *PAIRS[q], k)
            pooled, inter = (d1 + d2) / 2, d1 - d2
            per[k] = {"pooled": {"mean": float(pooled.mean()), "ci": list(rm.boot_ci(pooled))},
                      "interaction": {"mean": float(inter.mean()), "ci": list(rm.boot_ci(inter))},
                      "R": Rs[k]}
        out[name] = per
    return out


def read(S, taus) -> dict:
    missing = set(ARMS) - set(S)
    if missing:
        raise C8pnRuleRefused(f"missing arms {sorted(missing)}")
    if tuple(taus) != TAUS:
        raise C8pnRuleRefused(f"τ {tuple(taus)}, not {TAUS}")
    chk = rm._checks(S, taus)
    Rs = chk["R"]
    pairs = {n: rm._pair_d({k: _d(S, a, b, k) for k in taus}, Rs) for n, (a, b) in PAIRS.items()}
    cells = {n: v["cell"] for n, v in pairs.items()}
    return {**chk, "pairs": pairs, "R_n": r_n(chk["pass"], cells),
            "orders": {"BKup": shows(cells["M"], cells["X"]), "BKR": shows(cells["M_R"], cells["X_R"])},
            "beside": beside(S, taus, Rs), "occupancy": rm.occupancy(S)}
