"""Does a head's initial imbalance survive as a direction? (`MATH_TRAINING_SYMMETRY.md` §21; tier 1, description.)

Weights only, CPU. Ψ = V Vᵀ − Oᵀ O (OV) and Q Qᵀ − K Kᵀ on the non-rotary rows (QK), split into its trace and its
traceless fingerprint, each against what exact gradient flow with decay would keep (e^{−2λτ₁}).

    python -m tools.ts_psi0 plant                    # the planted checks; refuses
    python -m tools.ts_psi0 run                      # data/ts/x16/psi0.json, both models
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from tools import ts_invariants as ti

MODELS = ("pythia-410m", "pythia-70m")
KEEP_READABLE = 0.05
BAND = (0.5, 2.0)


class Psi0Error(RuntimeError):
    pass


def fingerprint(P: np.ndarray) -> np.ndarray:
    return P - np.trace(P) / len(P) * np.eye(len(P))


def cos(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.sum(A * B) / max(np.linalg.norm(A) * np.linalg.norm(B), 1e-300))


def split(Pt: np.ndarray, P0: np.ndarray, other0: np.ndarray, keep: float) -> Dict[str, float]:
    ft, f0 = fingerprint(Pt), fingerprint(P0)
    return {"c_I": float(np.trace(Pt) / (keep * np.trace(P0))),
            "c_f": float(np.sum(ft * f0) / (keep * np.sum(f0 * f0))),
            "cos": cos(ft, f0), "chance": cos(ft, fingerprint(other0))}


def word(cos_med: float, chance_975: float, c_f: float, keep: float) -> str:
    """§21's words at the last step."""
    above = cos_med > chance_975
    if keep < KEEP_READABLE:
        return "kept" if above else "gone"
    held = BAND[0] <= c_f <= BAND[1]
    if above and held:
        return "kept" if cos_med >= 0.5 else "outweighed"
    if c_f < BAND[0]:
        return "eroded"
    return "other"


def plant(seed: int = 0, k: int = 64, d: int = 1024) -> Dict:
    rng = np.random.default_rng(seed)

    def psi0():
        V = rng.standard_normal((k, d)) * math.sqrt(2 / (5 * d))
        O = rng.standard_normal((d, k)) * 2 / (24 * math.sqrt(d))
        return ti.psi(V, O.T)

    P0, Q0, keep = psi0(), psi0(), 0.6
    exact = split(keep * P0, P0, Q0, keep)
    G = rng.standard_normal((k, k))
    N = fingerprint((G + G.T) / 2)
    N *= 10 * keep * np.linalg.norm(fingerprint(P0)) / np.linalg.norm(N)
    noisy = split(keep * P0 + N, P0, Q0, keep)
    swapped = split(keep * (np.trace(P0) / k * np.eye(k) + fingerprint(Q0)), P0, Q0, keep)
    ok = (all(abs(exact[n] - 1) < 1e-9 for n in ("c_I", "c_f", "cos"))
          and abs(noisy["c_f"] - 1) <= 0.5 and noisy["cos"] < 0.3 and abs(swapped["c_f"]) < 0.3)
    return {"exact": exact, "noisy": noisy, "swapped": swapped, "pass": bool(ok)}


def heads_of(p, l: int):
    key = lambda n: p[f"gpt_neox.layers.{l}.{n}"]                                              # noqa: E731
    return (key("attention.query_key_value.weight"), key("attention.query_key_value.bias"),
            key("attention.dense.weight"), key("input_layernorm.weight"))


def psis(f: Dict) -> Dict[str, np.ndarray]:
    return {"ov": ti.psi(f["V"], f["O"].T), "qk": ti.psi(f["Q"][ti.ROT:], f["K"][ti.ROT:])}


def read_model(model: str) -> Dict:
    from tools.ts_weights import HUB, Ckpt
    peak = ti.PEAK[model]
    p0 = Ckpt(model, 0)
    L, nh = ti.SHAPE[p0["gpt_neox.embed_in.weight"].shape[1]]
    init = [[psis(ti.head_factors(*heads_of(p0, l), nh, h)) for h in range(nh)] for l in range(L)]
    steps: Dict[str, Dict] = {}
    for t in ti.steps_of(model, HUB):
        p, keep = Ckpt(model, t), math.exp(-2 * ti.LAM * ti.tau1(t, peak))
        rows: Dict[str, List[Dict]] = {"ov": [], "qk": []}
        for l in range(L):
            now = heads_of(p, l)
            for h in range(nh):
                pt = psis(ti.head_factors(*now, nh, h))
                for m in rows:
                    rows[m].append(split(pt[m], init[l][h][m], init[l][(h + 1) % nh][m], keep))
        steps[str(t)] = {"keep": keep, **{
            m: {**{n: float(np.median([r[n] for r in v])) for n in v[0]},
                "chance_975": float(np.quantile([r["chance"] for r in v], 0.975))}
            for m, v in rows.items()}}
    if str(ti.T) not in steps:                                     # §21's words are at 143000 and nowhere else
        raise Psi0Error(f"{model}: step {ti.T} is not among the checkpoints read ({sorted(steps, key=int)[-3:]})")
    last = steps[str(ti.T)]
    return {"steps": steps, "words": {m: word(last[m]["cos"], last[m]["chance_975"], last[m]["c_f"], last["keep"])
                                      for m in ("ov", "qk")}}


def run(out: Path) -> Dict:
    from core.records import write_record
    checks = plant()
    if not checks["pass"]:
        raise Psi0Error(f"planted checks fail: {checks}")
    rec = {"code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12], "plant": checks,
           "models": {m: read_model(m) for m in MODELS}}
    write_record(out / "psi0.json", rec, require=["models"])
    return rec


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plant", "run"])
    a = ap.parse_args(argv)
    if a.cmd == "plant":
        res = plant()
        print(res)
        return 0 if res["pass"] else 1
    else:
        rec = run(ti.OUT)
        for m, r in rec["models"].items():
            print(m, r["words"])
            for t in sorted(r["steps"], key=int):
                s = r["steps"][t]
                print(f"  {int(t):6d} keep {s['keep']:.3f} | " + " | ".join(
                    f"{k}: c_I {s[k]['c_I']:.2f} c_f {s[k]['c_f']:.2f} cos {s[k]['cos']:.2f} "
                    f"chance97.5 {s[k]['chance_975']:.2f}" for k in ("ov", "qk")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
