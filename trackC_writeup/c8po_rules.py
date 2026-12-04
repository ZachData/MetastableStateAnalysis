"""
trackC_writeup/c8po_rules.py — C8′ (o), timing against age (`design-C8po.md`; STATE Blocked 197 (b),
the user's). Pure (no torch); pushed before the shared-step S is computed.

**The question.** (m) and (n1) read early (overshoot 257–272) against late (289–304) at matched
offsets, so the late arm is 32 updates older at each read state. At the steps every arm holds,
320, 336 and 352, the two are the same age and the late arm is nearer its overshoot. Under the
stated assumption A-fade (an overshoot's added count does not grow 16–80 updates after it ends)
that tilts the read toward late, so early still above late there is not what age alone gives.

**Statistic** S3 per item and τ: (k)'s ``outside_count`` summed over ``SHARED``. **Cell, sign only**
(``sign_cell``): sign-flip p ≤ ``ALPHA`` and mean > 0 → "A above", < 0 → "B above", else "not
separated"; over τ one cell everywhere → it, else "mixed". No bar (R is a six-state quantity).

**R_o** (``r_o``), in this order: a check failed → descriptive; any pair "B above" → ``LATE``; all
four "A above" → ``BOTH`` (the paper keeps "timing"); B_K↑'s pair both "A above" → ``KUP_ONLY``;
BKR's both → ``R_ONLY``; else ``NOT_SHOWN``. Every label but ``BOTH`` words "timing or age".

**Checks:** positive control B_K↑ − BKL at the shared steps "A above"; planted null (random per-item
swaps of B_K↑ and BKL, share separated ≤ ``PLANT_MAX``). The known answer (six-state S re-derived
from the records equals the stored S) is the reader's and refuses.

**Input** ``C[arm][τ]``: an (items, 6) array of per-state outside counts, columns in
``steps(arm)`` order.
"""
from __future__ import annotations

import hashlib
from typing import Mapping, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pk_rules as pk
from trackC_writeup import c8pm_rules as rm
from trackC_writeup import c8pn_rules as rn

SHARED = (320, 336, 352)
ALPHA = rm.ALPHA
TAUS = rm.TAUS
PAIRS = rn.PAIRS                        # M, X (B_K↑'s order), M_R, X_R (BKR's)
POS_PAIR = rm.POS_PAIR                  # B_K↑ − BKL
POS_PAIR_R = ("BKR", "BKL_R")           # beside: the positive control on BKR's order
REP_PAIRS = rm.REP_PAIRS                # beside: R3
ARMS = rn.ARMS
N_PLANT, N_FLIP_PLANT, PLANT_MAX, SEED_PLANT = rm.N_PLANT, rm.N_FLIP_PLANT, rm.PLANT_MAX, rm.SEED_PLANT
#: beside: three-state reads at matched offsets (early's offsets, late's offsets)
MATCHED = {"off64-96": ((64, 80, 96), (64, 80, 96)), "off32-64": ((32, 48, 64), (32, 48, 64))}

A, B, NS, MIXED = "A above", "B above", "not separated", "mixed"
CHECK_FAILED = "descriptive: a check failed, nothing is worded"
LATE = "late above early at shared steps in at least one pair"
BOTH = "early above late at shared steps on both data orders"
KUP_ONLY = "early above late at shared steps on B_K↑'s order only"
R_ONLY = "early above late at shared steps on BKR's order only"
NOT_SHOWN = "early above late not shown at shared steps"
WORD = {BOTH: "timing"}                 # every other R_o: "timing or age"


class C8poRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8po_rules.py").read_bytes()).hexdigest()[:12]


def steps(arm: str):
    """The arm's six read states ((n1)'s ``states``: (k)'s offsets from its branch)."""
    return tuple(rn.states(arm))


def _cols(arm: str, want: Sequence[int]):
    st = steps(arm)
    missing = [s for s in want if s not in st]
    if missing:
        raise C8poRuleRefused(f"{arm} has no state {missing} (its states {st})")
    return [st.index(s) for s in want]


def s_over(C, arm: str, k: str, want: Sequence[int]) -> np.ndarray:
    c = np.asarray(C[arm][k])
    if c.ndim != 2 or c.shape[1] != 6:
        raise C8poRuleRefused(f"{arm} at {k}: counts of shape {c.shape}, not (items, 6)")
    return c[:, _cols(arm, want)].sum(axis=1)


def s_shared(C, arm: str, k: str) -> np.ndarray:
    return s_over(C, arm, k, SHARED)


def s_six(C, arm: str, k: str) -> np.ndarray:
    return s_over(C, arm, k, steps(arm))


def at_offsets(arm: str, offs: Sequence[int]):
    base = steps(arm)[0] - pk.POST_OFFSETS[0]
    return tuple(base + o for o in offs)


def sign_cell(d: Sequence[float], n_flip: int = rm.N_FLIP, seed: int = rm.SEED_FLIP,
              n_boot: int = rm.N_BOOT) -> dict:
    d = np.asarray(d, float)
    m, p = float(d.mean()), rm.sign_flip_mc(d, n_flip, seed)
    cell = (A if m > 0 else B) if p <= ALPHA and m != 0 else NS
    out = {"mean": m, "p": p, "n": int(len(d)), "n_nonzero": int((d != 0).sum()), "cell": cell}
    if n_boot:
        out["ci"] = list(rm.boot_ci(d, n_boot, seed + rm.SEED_BOOT))
    return out


def over_tau(cells: Mapping[str, str]) -> str:
    if not cells:
        raise C8poRuleRefused("no gated τ")
    v = set(cells.values())
    return v.pop() if len(v) == 1 else MIXED


def _pair(ds: Mapping[str, np.ndarray]) -> dict:
    per = {k: sign_cell(d) for k, d in ds.items()}
    return {"per_tau": per, "cell": over_tau({k: v["cell"] for k, v in per.items()})}


def _shared_d(C, a, b, k) -> np.ndarray:
    return s_shared(C, a, k).astype(float) - s_shared(C, b, k)


def planted_null(C, taus) -> dict:
    rng = np.random.default_rng(SEED_PLANT)
    out = {}
    for k in taus:
        d = _shared_d(C, *POS_PAIR, k)
        sep = 0
        for i in range(N_PLANT):
            s = rng.integers(0, 2, len(d)) * 2 - 1
            sep += sign_cell(s * d, N_FLIP_PLANT, seed=1000 + i, n_boot=0)["cell"] != NS
        out[k] = sep / N_PLANT
    return {"share_separated": out, "pass": all(v <= PLANT_MAX for v in out.values())}


def checks(C, taus) -> dict:
    pos = _pair({k: _shared_d(C, *POS_PAIR, k) for k in taus})
    plant = planted_null(C, taus)
    ok = {"positive": pos["cell"] == A, "planted_null": plant["pass"]}
    return {"positive": pos, "planted_null": plant, "checks": ok, "pass": all(ok.values())}


def r_o(ok: bool, cells: Mapping[str, str]) -> str:
    if not ok:
        return CHECK_FAILED
    if any(cells[n] == B for n in PAIRS):
        return LATE
    kup = cells["M"] == A and cells["X"] == A
    bkr = cells["M_R"] == A and cells["X_R"] == A
    if kup and bkr:
        return BOTH
    if kup:
        return KUP_ONLY
    if bkr:
        return R_ONLY
    return NOT_SHOWN


def word(ro: str) -> str:
    return WORD.get(ro, "timing or age")


def beside(C, taus) -> dict:
    r3 = {}
    for k in taus:
        ends = {}
        for a, b in REP_PAIRS:
            ci = rm.boot_ci(_shared_d(C, a, b, k))
            ends["-".join((a, b))] = list(ci)
        r3[k] = {"pairs": ends, "R3": max(rm.scale(v) for v in ends.values())}
    matched = {}
    for name, (oe, ol) in MATCHED.items():
        per_pair = {}
        for n, (a, b) in PAIRS.items():
            per_pair[n] = {"steps": {a: at_offsets(a, oe), b: at_offsets(b, ol)},
                           "per_tau": {k: sign_cell(s_over(C, a, k, at_offsets(a, oe)).astype(float)
                                                    - s_over(C, b, k, at_offsets(b, ol)))
                                       for k in taus}}
        matched[name] = per_pair
    per_state = {a: {"steps": list(steps(a)),
                     "mean": {k: np.asarray(C[a][k]).mean(axis=0).tolist() for k in taus}}
                 for a in C}
    pos_r = _pair({k: _shared_d(C, *POS_PAIR_R, k) for k in taus})
    occ = {a: {k: float(np.mean(s_shared(C, a, k) > 0)) for k in taus} for a in C}
    return {"R3": r3, "matched_offsets": matched, "per_state_mean": per_state,
            "positive_BKR_order": pos_r, "occupancy_shared": occ}


def read(C, taus) -> dict:
    missing = set(ARMS) - set(C)
    if missing:
        raise C8poRuleRefused(f"missing arms {sorted(missing)}")
    if tuple(taus) != TAUS:
        raise C8poRuleRefused(f"τ {tuple(taus)}, not {TAUS}")
    chk = checks(C, taus)
    pairs = {n: _pair({k: _shared_d(C, a, b, k) for k in taus}) for n, (a, b) in PAIRS.items()}
    ro = r_o(chk["pass"], {n: v["cell"] for n, v in pairs.items()})
    return {**chk, "shared": list(SHARED), "pairs": pairs, "R_o": ro, "word": word(ro),
            "beside": beside(C, taus)}
