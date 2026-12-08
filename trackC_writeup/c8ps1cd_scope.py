"""
trackC_writeup/c8ps1cd_scope.py — the scope of (s1′c)'s and (s1′d)'s "the dose's" (`/challenge-pr` on
#474, finding 1), written beside each reading as `scope.json` without touching the wrappers (whose
hashes the hybrids carry): S per state for the re-run and its original, the share of S at 288–320,
and the distances between the re-run and its original against the arm's step to the twin.

    python -m trackC_writeup.c8ps1cd_scope    # CPU, ≈ 2 min
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

import numpy as np

from trackA_force.a1a import REPO

TAU = "9.61e-05"
UNITS = {"s1c": ("c8ps1c", "c8ps1b", "trackC/c8p/2026-12-08-s1c"),
         "s1d": ("c8ps1d", None, "trackC/c8p/2026-12-08-s1d")}
SCOPE = ("stable under GPU nondeterminism from a shared step-256 state (the re-run and its original "
         "share 256, code, seed and order); not a test across starts or data orders")


def _s_per_state(mod: str | None):
    from trackC_writeup import c8ps1 as s1
    importlib.reload(s1)
    if mod:
        importlib.import_module("trackC_writeup." + mod).install()
    b = s1.base_counts(s1._items())
    return s1.ARM, (b[s1.ARM]["c"][TAU] - b[s1.TWIN]["c"][TAU]).mean(axis=0), s1.A_ROOT, s1.B_ROOT


def _dist(a: Path, b: Path, s: int) -> float:
    from safetensors.torch import load_file
    from trackC_writeup import c8ps1 as s1
    A, B = (load_file(str(r / "ckpt" / f"step{s}" / "model.safetensors")) for r in (a, b))
    return float(sum(float(((A[k].float() - B[k].float()) ** 2).sum()) for k in A if s1.where_safe(k)) ** 0.5)


def main() -> int:
    from core.records import write_record
    from trackC_writeup import c8ps1 as s1
    code = hashlib.sha256((REPO / "trackC_writeup/c8ps1cd_scope.py").read_bytes()).hexdigest()[:12]
    for unit, (mod, orig_mod, rel) in UNITS.items():
        arm, s_new, a_new, b_root = _s_per_state(mod)
        arm0, s_old, a_old, _ = _s_per_state(orig_mod)
        states = list(s1.STATES)
        dist = {str(s): {"rerun_vs_original": _dist(a_new, a_old, s), "original_vs_twin": _dist(a_old, b_root, s)}
                for s in (states[0], states[-1])}
        out = s1.DATA / rel
        body = {"what": "scope of R_home / R_home′ (`/challenge-pr` on #474, finding 1)", "code": code,
                "reading_sha": hashlib.sha256((out / "reading.json").read_bytes()).hexdigest()[:12],
                "scope": SCOPE, "tau": TAU, "states": states, "rerun": arm, "original": arm0,
                "S_per_state": {arm: s_new.tolist(), arm0: s_old.tolist()},
                "share_288_320": {arm: float(s_new[:3].sum() / s_new.sum()), arm0: float(s_old[:3].sum() / s_old.sum())},
                "param_distance": dist}
        write_record(out / "scope.json", body, require=(("S_per_state",),))
        print(json.dumps({unit: {k: body[k] for k in ("S_per_state", "share_288_320", "param_distance")}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
