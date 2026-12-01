"""
trackC_writeup/c8pk_rules.py — C8′ (k) (ROADMAP §8 C8′ (k); STATE Blocked 190 (a), the user's): the read
without rule T's span cutoff. The statistic, its null, its two checks and the labels, pure (no torch),
pushed before any (k) output (`design-C8pk.md`).

**The question.** (h) and (j) were each decided at rule T's 16-update span cutoff by one prompt: BKM
(0.999 × BKL's absolute step) reads "timing", BKX (0.982 ×; 1.001 × on the ratio scale) reads "none"
on the grid matched by offset to BKL's. Without the cutoff, does an overshoot right after the branch
leave more energy violations in the next 80 updates than BKL's overshoot leaves in its next 80?

**Unit of inference: the prompt** (V1, 7). The same 7 prompts are read in every arm, so the comparison
is paired.

**The statistic** ``S_a,τ(p)``: over the six shared post-overshoot offsets ``POST_OFFSETS`` (24, 32, 48,
64, 80, 96 updates after the arm's branch; the overshoot is offsets 1–16), the number of transitions
outside {T1, T2} that prompt p violates at τ, summed (the "summed size"). Every arm is read at
``BASE[arm]`` + offset: 256 for the early arms, 288 for BKL. For a pair (A, B): ``d(p) = S_A(p) − S_B(p)``.

**The null** (``sign_flip``): the seven d(p) independent, each symmetric about 0, so the 2⁷ = 128 sign
patterns of d are equally likely jointly (#403, CodeRabbit: within-prompt exchangeability alone is not
enough). Each arm is one trained run, so this is conditional on the two arms' weights: the prompts are
the random unit, and a shift shared by every prompt is a real difference between the two arms, not a
null event. The two-sided exact p is the share of patterns with |Σ sᵢdᵢ| ≥ |Σ dᵢ|. A prompt
with d = 0 adds nothing under any sign, so p is the same as on the nonzero prompts alone, and its floor
``p_min`` (all signs aligned) is 2 / 2ⁿ for n ≥ 1 nonzero prompts (1 at n = 0): ≤ ``ALPHA`` iff n ≥ 6.

Revised after `/challenge-pr` on #403 (findings 1–4), before any output.

**One cell** (one pair, one τ; ``cell``): p ≤ ``ALPHA`` and Σd > 0 → "A higher"; p ≤ ``ALPHA`` and Σd < 0
→ "B higher"; otherwise "not separated, resolvable" if ``p_min`` ≤ ``ALPHA``, else "not separated,
unresolvable" (no sign pattern of these |d| could reach ``ALPHA``). This is an attainability check,
not a power analysis (#403, finding 3): "resolvable" says only that 6 or 7 prompts moved, not that an
effect would have been seen. Over the gated τ (``over_tau``):
one label at every τ → it; all "not separated" of either kind, mixed → "not separated, unresolvable"
(the weaker); anything else → "mixed".

| pair (A − B) | role | passes iff (over the gated τ) |
|---|---|---|
| B_K↑ − BKD | plumbing check (BKD replicates B_K↑; #403, finding 2) | "not separated" of either kind; if every d is 0 at every τ it is marked "identical: plumbing only" |
| B_K↑ − BKL | positive control (P-SCH10 / C8′ U1: transient vs none) | "A higher" |
| BKM − BKL | read: early at BKL's absolute size | — |
| BKX − BKL | read: early at BKL's ratio-scale size | — |
| BKM − BKX | read: the two early arms against each other (#403, finding 1) | — |
| B_K − BKL, B_K − each early arm | beside, never read | — |

**R_k** (tier 1): either control fails → "descriptive: a control failed, nothing is worded". Else:

| BKM − BKL | BKX − BKL | R_k |
|---|---|---|
| A higher | A higher | "early above late at BKL's size, on both scales" |
| A higher | not separated (either kind), and BKM − BKX "A higher" | "early above late at BKL's absolute size only" |
| A higher | not separated (either kind), BKM − BKX not "A higher" | "BKM above late; BKX separated from neither" |
| not separated (either) | not separated (either) | "not separated at BKL's size, on 7 prompts" |
| B higher in either | | "late above early in at least one arm" |
| anything else | | "mixed: no label" |

**R_l** (whether ROADMAP §8 C8′ (l) is eligible; #403, finding 3): R_k "not separated" → "(l)
eligible", with the reason: "ties" if either read pair is unresolvable, else "dissenting prompts". More
states can move either; neither is read as a lack of effect, and more prompts would need new records.
Any other R_k → "(l) dropped".

**Beside, never read:** S per prompt per arm per τ; the same statistic over every shared offset 1–96
(``ALL_OFFSETS``); per prompt, the count of the six states with any outside violation.
"""
from __future__ import annotations

import hashlib
import itertools
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c4pdf_rules as rl

POST_OFFSETS = (24, 32, 48, 64, 80, 96)
ALL_OFFSETS = tuple(o for o in rl.OFFSETS if 1 <= o <= 96)
BASE = {"BKup": 256, "BKD": 256, "BKM": 256, "BKX": 256, "BK": 256, "BKL": 288}
ALPHA = 0.05
NULL_PAIR = ("BKup", "BKD")
POS_PAIR = ("BKup", "BKL")
READ_PAIRS = (("BKM", "BKL"), ("BKX", "BKL"), ("BKM", "BKX"))
BESIDE_PAIRS = (("BK", "BKL"), ("BKup", "BK"), ("BKM", "BK"), ("BKX", "BK"))
NOT_SEP = ("not separated, resolvable", "not separated, unresolvable")


class C8pkRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pk_rules.py").read_bytes()).hexdigest()[:12]


def states(arm: str, offsets: Sequence[int] = POST_OFFSETS) -> Tuple[int, ...]:
    if arm not in BASE:
        raise C8pkRuleRefused(f"arm {arm}")
    return tuple(BASE[arm] + o for o in offsets)


def outside_count(vio: np.ndarray) -> np.ndarray:
    """vio: (states, transitions) 0/1 for one prompt → per state, violated transitions outside {T1, T2}."""
    vio = np.asarray(vio)
    keep = [t for t in range(vio.shape[1]) if t not in rl.END_SET]
    return vio[:, keep].sum(axis=1)


def stat(per_prompt: Mapping[str, np.ndarray], prompts: Sequence[str]) -> np.ndarray:
    """S(p), the summed size over the rows given, per prompt in ``prompts``' order."""
    return np.array([int(outside_count(per_prompt[p]).sum()) for p in prompts])


def states_any(per_prompt: Mapping[str, np.ndarray], prompts: Sequence[str]) -> np.ndarray:
    return np.array([int((outside_count(per_prompt[p]) > 0).sum()) for p in prompts])


def _p_of(d: np.ndarray) -> float:
    obs = abs(float(d.sum()))
    tot = [abs(float(np.dot(s, d))) for s in itertools.product((1, -1), repeat=len(d))]
    return sum(t >= obs - 1e-9 for t in tot) / len(tot)


def sign_flip(d: Sequence[float]) -> dict:
    d = np.asarray(d, float)
    if d.ndim != 1 or len(d) == 0:
        raise C8pkRuleRefused(f"d of shape {d.shape}")
    return {"sum": float(d.sum()), "p": _p_of(d), "p_min": _p_of(np.abs(d)),
            "n_nonzero": int((d != 0).sum()), "n": int(len(d))}


def cell(sf: dict, alpha: float = ALPHA) -> str:
    if sf["p"] <= alpha and sf["sum"] > 0:
        return "A higher"
    if sf["p"] <= alpha and sf["sum"] < 0:
        return "B higher"
    return NOT_SEP[0] if sf["p_min"] <= alpha else NOT_SEP[1]


def over_tau(labels: Mapping[str, str]) -> str:
    if not labels:
        raise C8pkRuleRefused("no gated τ")
    v = set(labels.values())
    if len(v) == 1:
        return v.pop()
    return NOT_SEP[1] if v <= set(NOT_SEP) else "mixed"


def controls(null_lab: str, pos_lab: str, null_identical: bool = False) -> dict:
    return {"planted_null": {"label": null_lab, "pass": null_lab in NOT_SEP,
                             "kind": "identical: plumbing only" if null_identical else "replicate differs"},
            "positive": {"label": pos_lab, "pass": pos_lab == "A higher"}}


def r_k(ctl: dict, m_lab: str, x_lab: str, mx_lab: str) -> str:
    if not (ctl["planted_null"]["pass"] and ctl["positive"]["pass"]):
        return "descriptive: a control failed, nothing is worded"
    if "B higher" in (m_lab, x_lab):
        return "late above early in at least one arm"
    if m_lab == "A higher" and x_lab == "A higher":
        return "early above late at BKL's size, on both scales"
    if m_lab == "A higher" and x_lab in NOT_SEP:
        return ("early above late at BKL's absolute size only" if mx_lab == "A higher"
                else "BKM above late; BKX separated from neither")
    if m_lab in NOT_SEP and x_lab in NOT_SEP:
        return "not separated at BKL's size, on 7 prompts"
    return "mixed: no label"


def r_l(rk: str, m_lab: str, x_lab: str) -> str:
    if not rk.startswith("not separated"):
        return "(l) dropped"
    why = "ties" if NOT_SEP[1] in (m_lab, x_lab) else "dissenting prompts"
    return f"(l) eligible: not separated ({why}); more states may move it, more prompts need new records"


def read(S: Mapping[str, Mapping[str, np.ndarray]], taus: Sequence[str]) -> dict:
    """S[arm][τ] → S(p) over the prompts in one fixed order. Every pair, cell, control and label."""
    if not taus:
        raise C8pkRuleRefused("no gated τ")

    def pair(a, b):
        per = {}
        for k in taus:
            sa, sb = np.asarray(S[a][k]), np.asarray(S[b][k])
            if sa.shape != sb.shape:
                raise C8pkRuleRefused(f"{a}, {b} at {k}: {sa.shape} vs {sb.shape}")
            sf = sign_flip(sa - sb)
            per[k] = {**sf, "label": cell(sf)}
        return {"per_tau": per, "label": over_tau({k: v["label"] for k, v in per.items()})}

    out = {"pairs": {f"{a}-{b}": pair(a, b) for a, b in (NULL_PAIR, POS_PAIR) + READ_PAIRS},
           "beside": {f"{a}-{b}": pair(a, b) for a, b in BESIDE_PAIRS if a in S and b in S}}
    lab = {k: v["label"] for k, v in out["pairs"].items()}
    nul = out["pairs"]["-".join(NULL_PAIR)]["per_tau"]
    ctl = controls(lab["-".join(NULL_PAIR)], lab["-".join(POS_PAIR)],
                   null_identical=all(v["n_nonzero"] == 0 for v in nul.values()))
    m, x, mx = (lab["-".join(p)] for p in READ_PAIRS)
    rk = r_k(ctl, m, x, mx)
    return {**out, "controls": ctl, "R_k": rk, "R_l": r_l(rk, m, x)}
