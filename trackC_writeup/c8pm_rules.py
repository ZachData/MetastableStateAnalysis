"""
trackC_writeup/c8pm_rules.py — C8′ (m) (ROADMAP §8 C8′ (m); STATE Blocked 192 (ii) (a), taken by Claude
on the user's "just keep working", the user's to overrule): (k)'s question on prompt-library items,
with a bar against re-run spread. Pure (no torch), pushed before any (m) record (`design-C8pm.md`).
Revised after `/challenge-pr` on #406 (findings 1–5), before any record.

**The question** (as (k)): in the 80 updates after its overshoot, does an early arm at BKL's size
(BKM: absolute step; BKX: ratio scale) leave more energy violations per prompt than BKL leaves in
its 80? (k) could not say on 7 prompts (`status-C.md` "C8′ (k) on one page").

**Not (k)'s rule at a larger n** (`/challenge-pr` on #405, finding 1). (k)'s null is conditional on
each arm's one run, so with hundreds of prompts any two runs can separate. A read pair is worded
against the replicate pair's own difference, ``R``. **What R measures** (#406, finding 1; D5 (b),
the user's, 2026-11-30): the replicate is **BKR**, B_K↑'s recipe from A0's 256 on another data order
(`c8pm_train.py`: B_K↑'s own post-branch rows, permuted with seed ``c8pm_train.SEED_ORDER``), so R is
**re-run spread across data order** (the order and batch composition of the same rows, plus GPU
nondeterminism), not seed spread (the init and the rows before 256 are shared). BKD, B_K↑ re-run on
the **same** order (`design-C8ph.md`), is read beside (``SAME_ORDER_PAIR``), described, not a check.

**R's anchor** (STATE Blocked 193 (a), taken by Claude on the user's "continue here", 2026-12-01, the
user's to overrule; `/challenge-pr` on #408, finding 1): BKD is B_K↑'s recipe on B_K↑'s order too, so
BKD − BKR is an equally valid data-order pair. **R at each τ is the larger of the two pairs' R**
(``REP_PAIRS``), and BKD is therefore a required arm in U1 and U2. Changed after U1's first
calibration (`2026-11-30-m-u1`, R from B_K↑ − BKR only, which passed) and before any `test` record.

**Unit: the library item** (`core.library`, first k in library order). **S(p)** is (k)'s statistic,
unchanged. d(p) = S_A(p) − S_B(p).

**Per pair and τ** (``pair_cell``): ``mean`` = mean d; ``ci`` = 95 % percentile bootstrap of the mean
(``N_BOOT``, seed ``SEED_BOOT``); ``p`` = two-sided Monte Carlo sign-flip p of Σd, (1 + #{|Σ sᵢdᵢ| ≥
|Σd|}) / (``N_FLIP`` + 1), seed ``SEED_FLIP``; ``R`` = max(|lo|, |hi|) of a replicate pair's ``ci``,
the larger over ``REP_PAIRS``.

| cell | when |
|---|---|
| "A above, beyond re-run spread" | p ≤ α, mean > 0, ci lo > R |
| "A above, within re-run spread" | p ≤ α, mean > 0, ci lo ≤ R |
| "B above, …" (both kinds) | the same with signs reversed |
| "not separated, within re-run spread" | p > α and the ci inside [−R, R] (TOST-like) |
| "not separated, undecided" | p > α otherwise |

Over the gated τ (``over_tau``): one cell at every τ → it; else "mixed" (strict, as (k)).

**U1, the calibration on ``val``** (``calibrate``; B_K↑, BKR, BKD, BKL only, the read arms are
never recorded on ``val``). It passes iff all of:

1. **positive control**: B_K↑ − BKL "A above, beyond re-run spread" at every gated τ;
2. **planted null** (#406, finding 2): ``N_PLANT`` seeded swaps of B_K↑ and BKL per item, each read by
   the same cell, with ``N_FLIP_PLANT`` sign draws. The share of swaps not "not separated" must be
   ≤ ``PLANT_MAX`` at every τ (its size on the real items);
3. **R not degenerate**: R > 0 at every τ. If both pairs agree on every item, "beyond" would mean
   only "nonzero", so U1 then fails and says so (the "identical" case of (k)'s plumbing check).

``occupancy`` is reported. A failed U1 closes (m) at U1, the cause named; U2 is not run.

**U2, the read on ``test``** (``read``; registered by the user, or not run): U1's three checks again
on ``test``, then M = BKM − BKL, X = BKX − BKL, MX = BKM − BKX → **R_m**; beside it SZ = B_K↑ − BKM
(the same timing, ≈ 6 % in step) and TS = d_M − d_SZ = 2·S_BKM − S_BKL − S_BKup per item, read with
the bar √3·R (three runs' noise against the replicate's two; #406, finding 3) → **R_ts**.

**R_m** (``r_m``), over-τ cells of M, X, MX; checked in this order:

| condition | R_m |
|---|---|
| a check failed | "descriptive: a check failed, nothing is worded" |
| M or X "B above" (either kind) | "late above early in at least one arm" |
| M and X both "A above, beyond" | "early above late at BKL's size, on both scales, beyond re-run spread" |
| one "A above, beyond", the other "A above, within" | "early above late at BKL's size on both scales; beyond re-run spread on the {absolute / ratio} scale only" |
| M "A above, beyond", X not separated, MX "A above" | "early above late at BKL's absolute size only" |
| M "A above, beyond", X not separated, MX not separated | "BKM above late; BKX separated from neither" |
| X "A above, beyond", M not separated, MX "B above" | "early above late at BKL's ratio-scale size only" |
| X "A above, beyond", M not separated, MX not separated | "BKX above late; BKM separated from neither" |
| M and X both "not separated, within" | "early and late alike at BKL's size, within re-run spread" |
| M, X each "A above, within" or "not separated", at least one "A above, within" | "early above late only within re-run spread" |
| anything else (a "mixed" over τ included) | "mixed: no label" |

**R_ts** (#406, finding 3): "timing contrast above size contrast (32 updates vs ≈ 6 % step)" only if
TS is "A above, beyond"; "size contrast above timing contrast (…)" only if "B above, beyond"; else
"not separated beyond re-run spread". Beside R_m, descriptive of these two contrasts only. If a
check failed, R_ts is "descriptive: a check failed, nothing is worded", as R_m (CodeRabbit on #408).
"""
from __future__ import annotations

import hashlib
from typing import Mapping, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pk_rules as pk

ARMS_CAL = ("BKup", "BKR", "BKD", "BKL")
ARMS_READ = ("BKup", "BKR", "BKD", "BKM", "BKX", "BKL")
#: D5 (b) and Blocked 193 (a): the two data-order pairs; R is the larger of their R at each τ
REP_PAIRS = (("BKup", "BKR"), ("BKD", "BKR"))
SAME_ORDER_PAIR = ("BKup", "BKD")       # beside: the same-order re-run, described, not a check
POS_PAIR = ("BKup", "BKL")
READ_PAIRS = {"M": ("BKM", "BKL"), "X": ("BKX", "BKL"), "MX": ("BKM", "BKX"), "SZ": ("BKup", "BKM")}
ALPHA = 0.05
N_FLIP = 100_000
N_BOOT = 10_000
SEED_FLIP = 0
SEED_BOOT = 1
#: placed: 200 swaps put a share's MC error near ±0.015 at 0.05; 0.10 is 2α, a size check, not a fit
N_PLANT, N_FLIP_PLANT, N_BOOT_PLANT, PLANT_MAX, SEED_PLANT = 200, 5_000, 1_000, 0.10, 2
TS_SCALE = float(np.sqrt(3.0))
K_VAL = 256          # calibration items (library `val`, first k)
K_TEST = 256         # read items (library `test`, first k; the user's registration)
#: the gated τ arms U1 read (C4 U2's gate.json); pinned here so a changed gate refuses (#409, 2)
TAUS = ("9.61e-05", "0.0001", "0.0003")

A_BEYOND, A_WITHIN = "A above, beyond re-run spread", "A above, within re-run spread"
B_BEYOND, B_WITHIN = "B above, beyond re-run spread", "B above, within re-run spread"
NS_WITHIN, NS_UNDEC = "not separated, within re-run spread", "not separated, undecided"
A_ANY, B_ANY, NS_ANY = (A_BEYOND, A_WITHIN), (B_BEYOND, B_WITHIN), (NS_WITHIN, NS_UNDEC)


class C8pmRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pm_rules.py").read_bytes()).hexdigest()[:12]


def states(arm: str):
    """(k)'s six post-overshoot states; BKR branches at 256 as B_K↑ does."""
    if arm == "BKR":
        return pk.states("BKup")
    return pk.states(arm)


def sign_flip_mc(d: Sequence[float], n: int = N_FLIP, seed: int = SEED_FLIP) -> float:
    d = np.asarray(d, float)
    if d.ndim != 1 or len(d) == 0:
        raise C8pmRuleRefused(f"d of shape {d.shape}")
    obs = abs(d.sum())
    if obs == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    hits, done, chunk = 0, 0, 10_000
    while done < n:
        m = min(chunk, n - done)
        s = rng.integers(0, 2, size=(m, len(d)), dtype=np.int8) * 2 - 1
        hits += int((np.abs(s @ d) >= obs - 1e-9).sum())
        done += m
    return (1 + hits) / (n + 1)


def boot_ci(d: Sequence[float], n: int = N_BOOT, seed: int = SEED_BOOT) -> tuple:
    d = np.asarray(d, float)
    if d.ndim != 1 or len(d) < 2:
        raise C8pmRuleRefused(f"bootstrap needs ≥ 2 items, got {d.shape}")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def scale(ci_rep: Sequence[float]) -> float:
    """R: the largest |mean| the replicate pair's interval allows."""
    return float(max(abs(ci_rep[0]), abs(ci_rep[1])))


def cell(mean: float, p: float, ci: Sequence[float], R: float, alpha: float = ALPHA) -> str:
    lo, hi = ci
    if p <= alpha and mean > 0:
        return A_BEYOND if lo > R else A_WITHIN
    if p <= alpha and mean < 0:
        return B_BEYOND if hi < -R else B_WITHIN
    return NS_WITHIN if (-R <= lo and hi <= R) else NS_UNDEC


def pair_cell(d: Sequence[float], R: float, n_flip: int = N_FLIP, n_boot: int = N_BOOT,
              seed: int = SEED_FLIP) -> dict:
    d = np.asarray(d, float)
    m, p, ci = float(d.mean()), sign_flip_mc(d, n_flip, seed), boot_ci(d, n_boot, seed + SEED_BOOT)
    return {"mean": m, "p": p, "ci": list(ci), "R": R, "n": int(len(d)),
            "n_nonzero": int((d != 0).sum()), "cell": cell(m, p, ci, R)}


def over_tau(cells: Mapping[str, str]) -> str:
    if not cells:
        raise C8pmRuleRefused("no gated τ")
    v = set(cells.values())
    return v.pop() if len(v) == 1 else "mixed"


def occupancy(S: Mapping[str, Mapping[str, Sequence[int]]]) -> dict:
    """Per arm and τ: the share of items with S > 0, and of items at 0 on both control arms."""
    out = {a: {k: float(np.mean(np.asarray(v) > 0)) for k, v in S[a].items()} for a in S}
    if all(a in S for a in POS_PAIR):
        a, b = POS_PAIR
        out["both_zero_" + "-".join(POS_PAIR)] = {
            k: float(np.mean((np.asarray(S[a][k]) == 0) & (np.asarray(S[b][k]) == 0))) for k in S[a]}
    return out


def _d(S, a, b, k) -> np.ndarray:
    sa, sb = np.asarray(S[a][k], float), np.asarray(S[b][k], float)
    if sa.shape != sb.shape:
        raise C8pmRuleRefused(f"{a}, {b} at {k}: {sa.shape} vs {sb.shape}")
    return sa - sb


def _pair_d(ds: Mapping[str, np.ndarray], Rs: Mapping[str, float]) -> dict:
    per = {k: pair_cell(d, Rs[k]) for k, d in ds.items()}
    return {"per_tau": per, "cell": over_tau({k: v["cell"] for k, v in per.items()})}


def _replicate(S, taus, pair) -> dict:
    out = {}
    for k in taus:
        d = _d(S, *pair, k)
        ci = boot_ci(d)
        out[k] = {"mean": float(d.mean()), "ci": list(ci), "R": scale(ci), "n_nonzero": int((d != 0).sum())}
    return out


def planted_null(S, taus, Rs) -> dict:
    """Swap B_K↑ and BKL per item at random; the share of swaps the cell separates, per τ."""
    rng = np.random.default_rng(SEED_PLANT)
    out = {}
    for k in taus:
        d = _d(S, *POS_PAIR, k)
        sep = 0
        for i in range(N_PLANT):
            s = rng.integers(0, 2, len(d)) * 2 - 1
            c = pair_cell(s * d, Rs[k], N_FLIP_PLANT, N_BOOT_PLANT, seed=1000 + i)["cell"]
            sep += c not in NS_ANY
        out[k] = sep / N_PLANT
    return {"share_separated": out, "pass": all(v <= PLANT_MAX for v in out.values())}


def _checks(S, taus) -> dict:
    missing = {a for p in REP_PAIRS for a in p} - set(S)
    if missing:
        raise C8pmRuleRefused(f"R needs both data-order pairs {REP_PAIRS}; missing {sorted(missing)}")
    rep = {"-".join(p): _replicate(S, taus, p) for p in REP_PAIRS}
    Rs = {k: max(v[k]["R"] for v in rep.values()) for k in taus}
    pos = _pair_d({k: _d(S, *POS_PAIR, k) for k in taus}, Rs)
    plant = planted_null(S, taus, Rs)
    degenerate = [k for k in taus if Rs[k] == 0]
    ok = {"positive": pos["cell"] == A_BEYOND, "planted_null": plant["pass"], "R_nonzero": not degenerate}
    beside = _replicate(S, taus, SAME_ORDER_PAIR) if all(a in S for a in SAME_ORDER_PAIR) else None
    return {"replicate": rep, "R": Rs, "positive": pos, "planted_null": plant, "R_degenerate_at": degenerate,
            "checks": ok, "pass": all(ok.values()), "beside_same_order": beside}


def calibrate(S, taus) -> dict:
    """U1 on `val`: the three checks only. Refuses a read arm in S."""
    extra = set(S) - set(ARMS_CAL)
    if extra:
        raise C8pmRuleRefused(f"the calibration reads only {ARMS_CAL}; got {sorted(extra)}")
    return {**_checks(S, taus), "occupancy": occupancy(S)}


def r_m(ok: bool, m: str, x: str, mx: str) -> str:
    if not ok:
        return "descriptive: a check failed, nothing is worded"
    if m in B_ANY or x in B_ANY:
        return "late above early in at least one arm"
    if m == A_BEYOND and x == A_BEYOND:
        return "early above late at BKL's size, on both scales, beyond re-run spread"
    if {m, x} == {A_BEYOND, A_WITHIN}:
        which = "absolute" if m == A_BEYOND else "ratio"
        return (f"early above late at BKL's size on both scales; beyond re-run spread on the {which} "
                "scale only")
    if m == A_BEYOND and x in NS_ANY:
        if mx in A_ANY:
            return "early above late at BKL's absolute size only"
        return "BKM above late; BKX separated from neither" if mx in NS_ANY else "mixed: no label"
    if x == A_BEYOND and m in NS_ANY:
        if mx in B_ANY:
            return "early above late at BKL's ratio-scale size only"
        return "BKX above late; BKM separated from neither" if mx in NS_ANY else "mixed: no label"
    if m == NS_WITHIN and x == NS_WITHIN:
        return "early and late alike at BKL's size, within re-run spread"
    ok_cells = {A_WITHIN} | set(NS_ANY)
    if m in ok_cells and x in ok_cells and A_WITHIN in (m, x):
        return "early above late only within re-run spread"
    return "mixed: no label"


def r_ts(ts: str) -> str:
    if ts == A_BEYOND:
        return "timing contrast above size contrast (32 updates vs ≈ 6 % step)"
    if ts == B_BEYOND:
        return "size contrast above timing contrast (32 updates vs ≈ 6 % step)"
    return "not separated beyond re-run spread"


def read(S, taus) -> dict:
    """U2 on `test` (registered): U1's checks again, the read pairs, R_m and R_ts."""
    missing = set(ARMS_READ) - set(S)
    if missing:
        raise C8pmRuleRefused(f"missing arms {sorted(missing)}")
    chk = _checks(S, taus)
    Rs = chk["R"]
    pairs = {name: _pair_d({k: _d(S, a, b, k) for k in taus}, Rs) for name, (a, b) in READ_PAIRS.items()}
    ts_d = {k: 2 * np.asarray(S["BKM"][k], float) - np.asarray(S["BKL"][k], float)
            - np.asarray(S["BKup"][k], float) for k in taus}
    ts = _pair_d(ts_d, {k: TS_SCALE * Rs[k] for k in taus})
    rm = r_m(chk["pass"], pairs["M"]["cell"], pairs["X"]["cell"], pairs["MX"]["cell"])
    rts = r_ts(ts["cell"]) if chk["pass"] else "descriptive: a check failed, nothing is worded"
    return {**chk, "pairs": pairs, "TS": ts, "R_m": rm, "R_ts": rts, "occupancy": occupancy(S)}
