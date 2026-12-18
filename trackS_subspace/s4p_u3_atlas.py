"""
trackS_subspace/s4p_u3_atlas.py — S4′ U3's D5: S1's atlas on the toys, as description (`design-S4p.md`
D5 (b), the user's 2026-12-10: "S1's mean projector and R1′ on Tu4 at the four Qc′ steps; whether the
previous-token head's write space sits in the induction head's key space beyond Haar"; no gate
claimed). Weights only. Written 2026-12-18 before any of its output.

**Bases** (S1's families, `s1.singular_bases`, r = 16 of the toy's d_head 32), in S1's column
convention: OV = (W_V W_O)ᵀ = A Bᵀ with A = W_Oᵀ, B = W_V (``ov_write``: left, ``ov_read``: right);
QK: logit = xᵀ M y with M = W_Q W_Kᵀ, A = W_Q, B = W_K (``qk_query``: left, ``qk_key``: right).
**R1′ per family** over the pool of all 32 heads: PR, PR₀ (d = 256), ρ = PR / PR₀ (`s1.pr_of`), and the
Haar band (min, max of PR over 2000 draws of independent 16-dim subspaces in R^256, `s1.haar_tr2`).
**The composition** (D5's question): the previous-token head p and the induction head q at the step
(U2's probe argmaxes, `u2_read/<run>/steps/step<s>.json`), when p's layer is below q's: the overlap
ω = ‖U_writeᵀ U_keyᵀ‖²_F / r (1 when the write space lies in the key space; r/d = 0.0625 in
expectation for independent Haar subspaces), against 2000 Haar draws (its band and 99th percentile).
Beside: q's key side with its LayerNorm gain folded in (W_K → diag(g_ln1) W_K, S1's "LN1 gain
folded into the read side").

**Choices fixed here before any output:** (1) steps: each Tu4 plain run's Qc′ steps under the amended
floor (`s4p_u3.run_steps`), the inits beside at step 0 (seed 0). (2) "beyond Haar" (description) =
ω above the 2000 draws' maximum; the 99th percentile is reported beside. (3) When p's layer ≥ q's,
the pair is "not a composition pair at this step" and ω is reported beside only. (4) Seeds of the
null: `seed_for("S4p", "U3", "atlas", kind)`.

    python -m trackS_subspace.s4p_u3_atlas run --u2 <u2_read dir> --out <dir>

Tier 1, description (nothing registered).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

R = 16
D = 256
N_NULL = 2000
FAMS = ("ov_write", "ov_read", "qk_query", "qk_key")
RUNS = ("Tu4_plain_s0", "Tu4_plain_s1", "Tu4_plain_s2")


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def head_bases(w: Dict, l: int, h: int, r: int = R, ln_fold: bool = False) -> Dict[str, np.ndarray]:
    from trackS_subspace import s1
    pre = f"blocks.{l}.attn."
    WQ, WK, WV, WO = (np.asarray(w[pre + k][h], dtype=np.float64) for k in ("W_Q", "W_K", "W_V", "W_O"))
    if ln_fold:
        g = np.asarray(w[f"blocks.{l}.ln1.w"], dtype=np.float64)
        WQ, WK, WV = g[:, None] * WQ, g[:, None] * WK, g[:, None] * WV
    ow, orr = s1.singular_bases(WO.T, WV, r)
    qq, qk = s1.singular_bases(WQ, WK, r)
    return {"ov_write": ow, "ov_read": orr, "qk_query": qq, "qk_key": qk}


def overlap(U: np.ndarray, W: np.ndarray) -> float:
    return float(np.sum((U.T @ W) ** 2) / U.shape[1])


def overlap_null(r: int, d: int, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        U = np.linalg.qr(rng.standard_normal((d, r)))[0]
        W = np.linalg.qr(rng.standard_normal((d, r)))[0]
        out[i] = overlap(U, W)
    return out


def pr_band(n_heads: int, r: int, d: int, seed: int) -> Dict:
    from trackS_subspace import s1
    tr2, _ = s1.haar_tr2([r] * n_heads, N_NULL, seed, d=d)
    K = n_heads * r
    p = (K / n_heads) ** 2 / tr2
    return {"PR_min": float(p.min()), "PR_max": float(p.max()), "PR0": s1.pr0([r] * n_heads, d=d)}


def step_atlas(w: Dict, L: int, H: int, prev: Optional[str], ind: Optional[str], band: Dict, onull: np.ndarray) -> Dict:
    from trackS_subspace import s1
    hb = {(l, h): head_bases(w, l, h) for l in range(L) for h in range(H)}
    out = {"R1p": {}}
    for f in FAMS:
        x = s1.pr_of([hb[k][f] for k in sorted(hb)])
        x["beyond_band"] = ("below" if x["PR"] < band["PR_min"] else "above" if x["PR"] > band["PR_max"] else "inside")
        out["R1p"][f] = x
    if prev and ind:
        (pl, ph), (ql, qh) = (tuple(int(v) for v in s.split(".")) for s in (prev, ind))
        om = overlap(hb[(pl, ph)]["ov_write"], hb[(ql, qh)]["qk_key"])
        kf = head_bases(w, ql, qh, ln_fold=True)["qk_key"]
        out["composition"] = {"prev": prev, "ind": ind, "pair": pl < ql, "omega": om,
                              "omega_ln_folded": overlap(hb[(pl, ph)]["ov_write"], kf),
                              "null_max": float(onull.max()), "null_p99": float(np.quantile(onull, 0.99)),
                              "null_mean": float(onull.mean()),
                              "reading": ("not a composition pair at this step" if pl >= ql else
                                          "beyond Haar" if om > onull.max() else "not beyond Haar")}
    return out


def cmd_run(a) -> int:
    import torch
    from core.records import write_record
    from trackB_circuit.b2a import seed_for
    from trackS_subspace import s4p_train as t
    from trackS_subspace import s4p_u3 as u3
    u2_dir, out = Path(a.u2), Path(a.out)
    runs_dir = Path(a.runs)
    band = pr_band(32, R, D, seed_for("S4p", "U3", "atlas", "pr"))
    onull = overlap_null(R, D, N_NULL, seed_for("S4p", "U3", "atlas", "omega") % (2 ** 32))
    res = {"code": code_sha(), "design": "trackS_subspace/design-S4p.md D5 (b)", "band": band,
           "omega_null": {"max": float(onull.max()), "p99": float(np.quantile(onull, 0.99)), "mean": float(onull.mean()),
                          "expected": R / D}, "runs": {}}
    for name in RUNS:
        run = runs_dir / name
        st = u3.run_steps(run, u2_dir)
        rows = {}
        for s in st["amended"]["steps"]:
            w = {k: v.cpu().numpy() for k, v in t.load_ckpt(run, s, "cpu").items()}
            pr = json.loads((u2_dir / name / "steps" / f"step{s}.json").read_text())["probe"]
            rows[str(s)] = step_atlas(w, 4, 8, pr["prev_argmax"], pr["prefix_argmax"], band, onull)
        res["runs"][name] = rows
    w0 = {k: v.detach().cpu().numpy() for k, v in t.expand(t.init_params("Tu4", 0, "cpu"), "Tu4").items()}
    res["init0"] = step_atlas(w0, 4, 8, None, None, band, onull)
    res["rho_flat"] = [res["runs"][n][s]["R1p"][f]["rho"] for n in RUNS for s in res["runs"][n] for f in FAMS]
    write_record(out / "atlas.json", res, require=["rho_flat"])
    print("band", json.dumps(band), "omega null", json.dumps(res["omega_null"]))
    for n, rows in res["runs"].items():
        for s, x in rows.items():
            c = x.get("composition", {})
            print(f"{n} {s}: " + "; ".join(f"{f} ρ {x['R1p'][f]['rho']:.3f} ({x['R1p'][f]['beyond_band']})" for f in FAMS)
                  + f"; prev {c.get('prev')} → ind {c.get('ind')}: ω {c.get('omega', float('nan')):.3f} "
                  f"(LN {c.get('omega_ln_folded', float('nan')):.3f}) {c.get('reading')}")
    print("init0: " + "; ".join(f"{f} ρ {res['init0']['R1p'][f]['rho']:.3f}" for f in FAMS))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--u2", required=True)
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_run)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
