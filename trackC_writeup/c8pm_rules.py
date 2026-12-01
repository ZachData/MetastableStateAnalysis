"""
trackC_writeup/c8pm_rules.py — C8′ (m) (ROADMAP §8 C8′ (m); STATE Blocked 192 (ii) (a), taken by Claude
on the user's "just keep working", the user's to overrule): (k)'s question on prompt-library items,
with a bar against run-to-run spread. Pure (no torch), pushed before any (m) record (`design-C8pm.md`).

**The question** (as (k)): in the 80 updates after its overshoot, does an early arm at BKL's size
(BKM: absolute step; BKX: ratio scale) leave more energy violations per prompt than BKL leaves in
its 80? (k) could not say on 7 prompts (`status-C.md` "C8′ (k) on one page").

**Not (k)'s rule at a larger n** (`/challenge-pr` on #405, finding 1). (k)'s null is conditional on
each arm's one run, so with hundreds of prompts any two runs can separate, the replicate pair too.
Here a read pair is worded only against the replicate pair's own difference (``R``, below).

**Unit: the library item** (`core.library`, first k in library order). **S(p)** is (k)'s statistic,
unchanged: transitions outside {T1, T2} violated at τ, summed over the six post-overshoot offsets
``c8pk_rules.POST_OFFSETS`` after each arm's branch (``c8pk_rules.states``). d(p) = S_A(p) − S_B(p).

**Per pair and τ** (``pair_cell``):

- ``mean`` = mean d; ``ci`` = 95 % percentile bootstrap of the mean over items (``N_BOOT`` resamples,
  seed ``SEED_BOOT``);
- ``p`` = two-sided Monte Carlo sign-flip p of Σd, (1 + #{|Σ sᵢdᵢ| ≥ |Σd|}) / (``N_FLIP`` + 1), seed
  ``SEED_FLIP`` (the exact 2ⁿ enumeration of (k) does not scale; its floor here is 1/(N_FLIP + 1));
- ``R`` = the replicate pair's (B_K↑ − BKD) run-to-run scale at that τ: max(|lo|, |hi|) of its ``ci``.

| cell | when |
|---|---|
| "A above, beyond replicate" | p ≤ α, mean > 0, ci lo > R |
| "A above, within replicate" | p ≤ α, mean > 0, ci lo ≤ R |
| "B above, beyond replicate" / "B above, within replicate" | the same with signs reversed |
| "not separated, within replicate" | p > α and the ci inside [−R, R] (a TOST-like equivalence) |
| "not separated, undecided" | p > α otherwise |

Over the gated τ (``over_tau``): one cell at every τ → it; else "mixed".

**The checks.** The calibration (U1, library ``val``) reads **only** B_K↑, BKD and BKL: the positive
control B_K↑ − BKL must read "A above, beyond replicate" at every gated τ (so R is smaller than the
effect the instrument is known to see), and ``occupancy`` is reported. The read pairs are not computed
on ``val``. The read (U2) runs on the sealed ``test`` split only after the user registers it, and
repeats the positive control there; either failure → (m) descriptive.

**Read pairs** (U2): M = BKM − BKL, X = BKX − BKL, MX = BKM − BKX; beside the label, the size contrast
SZ = B_K↑ − BKM (same timing, ≈ 6 % in step; #405, finding 3) and TS, the timing-minus-size contrast
per item, d_M − d_SZ = 2·S_BKM − S_BKL − S_BKup, by the same cell with R.

**R_m** (``r_m``), over-τ cells of M, X, MX:

| condition (checked in this order) | R_m |
|---|---|
| a control failed | "descriptive: a control failed, nothing is worded" |
| M or X "B above", either kind | "late above early in at least one arm" |
| M and X both "A above, beyond replicate" | "early above late at BKL's size, on both scales, beyond run-to-run spread" |
| M "A above, beyond", X not "A above", MX "A above" (either kind) | "early above late at BKL's absolute size only" |
| M "A above, beyond", X not "A above", MX not separated (either kind) | "BKM above late; BKX separated from neither" |
| M and X both "not separated, within replicate" | "early and late alike at BKL's size, within run-to-run spread" |
| M and X each "A above" or "not separated", at least one "A above, within replicate", neither "A above, beyond" | "early above late only within run-to-run spread" |
| anything else (MX "B above" in rows 4–5's case included: (k)'s hole, CodeRabbit on #404) | "mixed: no label" |

**R_ts** (beside the label, tier as R_m): TS's over-τ cell, as "timing above size" / "size above
timing" / "not separated" (the cell's kind kept in the reading).
"""
from __future__ import annotations

import hashlib
from typing import Mapping, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pk_rules as pk

ARMS_CAL = ("BKup", "BKD", "BKL")
ARMS_READ = ("BKup", "BKD", "BKM", "BKX", "BKL")
REP_PAIR = ("BKup", "BKD")
POS_PAIR = ("BKup", "BKL")
READ_PAIRS = {"M": ("BKM", "BKL"), "X": ("BKX", "BKL"), "MX": ("BKM", "BKX"), "SZ": ("BKup", "BKM")}
ALPHA = 0.05
N_FLIP = 100_000
N_BOOT = 10_000
SEED_FLIP = 0
SEED_BOOT = 1
K_VAL = 256          # calibration items (library `val`, first k)
K_TEST = 256         # read items (library `test`, first k; the user's registration)

A_BEYOND, A_WITHIN = "A above, beyond replicate", "A above, within replicate"
B_BEYOND, B_WITHIN = "B above, beyond replicate", "B above, within replicate"
NS_WITHIN, NS_UNDEC = "not separated, within replicate", "not separated, undecided"
A_ANY, B_ANY, NS_ANY = (A_BEYOND, A_WITHIN), (B_BEYOND, B_WITHIN), (NS_WITHIN, NS_UNDEC)


class C8pmRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pm_rules.py").read_bytes()).hexdigest()[:12]


def states(arm: str):
    return pk.states(arm)


def stat(per_prompt, prompts):
    return pk.stat(per_prompt, prompts)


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


def pair_cell(d: Sequence[float], R: float) -> dict:
    d = np.asarray(d, float)
    m, p, ci = float(d.mean()), sign_flip_mc(d), boot_ci(d)
    return {"mean": m, "p": p, "ci": list(ci), "R": R, "n": int(len(d)),
            "n_nonzero": int((d != 0).sum()), "cell": cell(m, p, ci, R)}


def over_tau(cells: Mapping[str, str]) -> str:
    if not cells:
        raise C8pmRuleRefused("no gated τ")
    v = set(cells.values())
    return v.pop() if len(v) == 1 else "mixed"


def occupancy(S: Mapping[str, Mapping[str, Sequence[int]]]) -> dict:
    """Per arm and τ: the share of items with S > 0, and of items tied at 0 on both control arms."""
    out = {a: {k: float(np.mean(np.asarray(v) > 0)) for k, v in S[a].items()} for a in S}
    if all(a in S for a in POS_PAIR):
        a, b = POS_PAIR
        out["both_zero_" + "-".join(POS_PAIR)] = {
            k: float(np.mean((np.asarray(S[a][k]) == 0) & (np.asarray(S[b][k]) == 0))) for k in S[a]}
    return out


def _pair(S, a, b, taus, Rs) -> dict:
    per = {}
    for k in taus:
        sa, sb = np.asarray(S[a][k]), np.asarray(S[b][k])
        if sa.shape != sb.shape:
            raise C8pmRuleRefused(f"{a}, {b} at {k}: {sa.shape} vs {sb.shape}")
        per[k] = pair_cell(sa - sb, Rs[k])
    return {"per_tau": per, "cell": over_tau({k: v["cell"] for k, v in per.items()})}


def _replicate(S, taus) -> dict:
    a, b = REP_PAIR
    out = {}
    for k in taus:
        d = np.asarray(S[a][k], float) - np.asarray(S[b][k], float)
        ci = boot_ci(d)
        out[k] = {"mean": float(d.mean()), "ci": list(ci), "R": scale(ci), "n_nonzero": int((d != 0).sum())}
    return out


def calibrate(S, taus) -> dict:
    """U1 on `val`: the replicate scale and the positive control only. Refuses a read arm in S."""
    extra = set(S) - set(ARMS_CAL)
    if extra:
        raise C8pmRuleRefused(f"the calibration reads only {ARMS_CAL}; got {sorted(extra)}")
    rep = _replicate(S, taus)
    Rs = {k: rep[k]["R"] for k in taus}
    pos = _pair(S, *POS_PAIR, taus, Rs)
    return {"replicate": rep, "positive": pos, "positive_pass": pos["cell"] == A_BEYOND,
            "occupancy": occupancy(S)}


def r_m(pos_pass: bool, m: str, x: str, mx: str) -> str:
    if not pos_pass:
        return "descriptive: a control failed, nothing is worded"
    if m in B_ANY or x in B_ANY:
        return "late above early in at least one arm"
    if m == A_BEYOND and x == A_BEYOND:
        return "early above late at BKL's size, on both scales, beyond run-to-run spread"
    if m == A_BEYOND and x not in A_ANY:
        if mx in A_ANY:
            return "early above late at BKL's absolute size only"
        if mx in NS_ANY:
            return "BKM above late; BKX separated from neither"
        return "mixed: no label"
    if m == NS_WITHIN and x == NS_WITHIN:
        return "early and late alike at BKL's size, within run-to-run spread"
    ok = set(A_ANY) | set(NS_ANY)
    if m in ok and x in ok and A_WITHIN in (m, x) and A_BEYOND not in (m, x):
        return "early above late only within run-to-run spread"
    return "mixed: no label"


def r_ts(ts: str) -> str:
    if ts in A_ANY:
        return "timing above size"
    if ts in B_ANY:
        return "size above timing"
    return "not separated" if ts in NS_ANY else "mixed"


def read(S, taus) -> dict:
    """U2 on `test` (registered): the controls again, the read pairs, R_m and R_ts."""
    missing = set(ARMS_READ) - set(S)
    if missing:
        raise C8pmRuleRefused(f"missing arms {sorted(missing)}")
    rep = _replicate(S, taus)
    Rs = {k: rep[k]["R"] for k in taus}
    pos = _pair(S, *POS_PAIR, taus, Rs)
    pairs = {name: _pair(S, a, b, taus, Rs) for name, (a, b) in READ_PAIRS.items()}
    ts_S = {"TS": {k: 2 * np.asarray(S["BKM"][k]) - np.asarray(S["BKL"][k]) - np.asarray(S["BKup"][k])
                   for k in taus}, "ZERO": {k: np.zeros(len(S["BKM"][k]), int) for k in taus}}
    ts = _pair(ts_S, "TS", "ZERO", taus, Rs)
    pos_pass = pos["cell"] == A_BEYOND
    rm = r_m(pos_pass, pairs["M"]["cell"], pairs["X"]["cell"], pairs["MX"]["cell"])
    return {"replicate": rep, "positive": pos, "positive_pass": pos_pass, "pairs": pairs, "TS": ts,
            "R_m": rm, "R_ts": r_ts(ts["cell"]), "occupancy": occupancy(S)}
