"""
trackC_writeup/c8pr_rules.py — C8′ (r), the onset states' curvature and the overshoot's weight step
(`design-C8pr.md`). Pure; pushed before any λ or displacement.

R_curv on ρ = λ_raw(256) / λ_raw(BK_3 at 288), gated by a known answer (B_K at 288, U2's 14.94, within
5 %) and every power iteration converged. R_disp on κ = d(BKd158_3, 280) / d(BKLd158_3, 312), each d
required above the same-code re-run's d at its step.
"""
from __future__ import annotations

import hashlib
from typing import Mapping

from trackA_force.a1a import REPO

KNOWN = 14.94                  # U2's raw λ on B_K at 288 (lam.jsonl, 14.9445…)
KNOWN_TOL = 0.05
RHO_HI, RHO_LO = 2.0, 0.5
KAPPA_HI = 1.5
EARLY_D, LATE_D = ("BKd158_3", 280), ("BKLd158_3", 312)

CHECK_FAILED = "descriptive: the instrument failed its check"
EARLY_SHARP = "the early onset state is sharper than the late one (≥ 2×)"
LATE_SHARP = "the late onset state is sharper (≥ 2×)"
CURV_SAME = "the onset states' curvature is comparable (within 2×)"
NOISE = "not above re-run noise: not read"
MORE_EARLY = "the same factor moves the weights more early (≥ 1.5×)"
MORE_LATE = "the same factor moves the weights more late (≥ 1.5×)"
DISP_SAME = "the same factor moves the weights comparably early and late"


class C8prRuleRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pr_rules.py").read_bytes()).hexdigest()[:12]


def known_ok(lam_known: float) -> bool:
    return abs(lam_known - KNOWN) <= KNOWN_TOL * KNOWN


def r_curv(lam256: float, lam288: float, lam_known: float, all_converged: bool) -> dict:
    if not (lam256 > 0 and lam288 > 0):
        raise C8prRuleRefused(f"λ 256 {lam256}, 288 {lam288}: a top eigenvalue by magnitude should be positive here")
    rho = lam256 / lam288
    if not (all_converged and known_ok(lam_known)):
        return {"rho": rho, "R_curv": CHECK_FAILED}
    lab = EARLY_SHARP if rho >= RHO_HI else LATE_SHARP if rho <= RHO_LO else CURV_SAME
    return {"rho": rho, "R_curv": lab}


def r_disp(d: Mapping[tuple, float], d_null: Mapping[int, float]) -> dict:
    """``d``: (arm, step) → ‖θ_arm − θ_BK_3‖; ``d_null``: step → ‖θ_BK_3b − θ_BK_3‖."""
    de, dl = d[EARLY_D], d[LATE_D]
    ne, nl = d_null[EARLY_D[1]], d_null[LATE_D[1]]
    kappa = de / dl if dl > 0 else float("inf")
    if not (de > ne and dl > nl):
        return {"kappa": kappa, "R_disp": NOISE}
    lab = MORE_EARLY if kappa >= KAPPA_HI else MORE_LATE if kappa <= 1 / KAPPA_HI else DISP_SAME
    return {"kappa": kappa, "R_disp": lab}
