"""X19a‴, beside (post hoc; `/challenge-pr` on #488 round 4, finding 1): is the turned heads' write **size** flat across
PCs 1–10, or only its cosine?  No rule, no label moves; description beside `x19a3`'s frozen reading.

Per turned head h, prompt p and PC_k (X19a‴'s records, seeds 0–9, step 1000), with M~ = O V Gamma Pi (X19a's):
  n_k = ||M~ u_k|| / median_v ||M~ v||        the write's size, against the head's own random-direction median;
  s_k = −<u_k, M~ u_k> / median_v ||M~ v||    the part written against u_k (= −a_k n_k).
Each gets its least-squares slope on ln var_k (ln n_k for the size); medians over (h, p); the two plants of `x19a3`
(span, variance; β matched as in the read) give the same quantities, so each real slope is placed as
λ = (real − span) / (var − span), as the read's λ.

    METS_DATA=<main>/data HF_HOME=… python -m trackC_writeup.x19a3_size    # CPU, ≈ 1 min a seed
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from core.records import write_record
from trackC_writeup import x19a3 as x
from trackC_writeup import x19p_pc as xp


def code_sha() -> str:
    return hashlib.sha256((x.REPO / "trackC_writeup/x19a3_size.py").read_bytes()).hexdigest()[:12]


def real_size(model, pcs: np.ndarray, mask: np.ndarray):
    """n and s (heads, prompts, K) for the turned heads, in `x19a3.real_of`'s row order."""
    from trackC_writeup.x19a import directions, eff_B, head_factors
    Vr = directions(pcs.shape[-1])
    H = model.config.num_attention_heads
    n_out, s_out = [], []
    for li, layer in enumerate(model.gpt_neox.layers):
        hs = np.nonzero(mask[li])[0]
        if not len(hs):
            continue
        heads, g = head_factors(layer, H)
        for h in hs:
            O, V = heads[h]
            Be = eff_B(V, g)
            ref = float(np.median(np.linalg.norm(O @ (Be @ Vr), axis=0)))
            nr, sr = [], []
            for p in range(pcs.shape[0]):
                U = pcs[p, li].T
                W = O @ (Be @ U)
                nr.append(np.linalg.norm(W, axis=0) / ref)
                sr.append(-(U * W).sum(0) / ref)
            n_out.append(nr)
            s_out.append(sr)
    return np.array(n_out), np.array(s_out)


def plant_size(parts_pc: np.ndarray, parts_r: np.ndarray, beta: float):
    """The same n and s for a plant M = −β X + G, from `x19p_pc.cos_parts` columns (ux, uy, xx, xy, yy)."""
    ux, uy, xx, xy, yy = np.moveaxis(parts_pc, -1, 0)
    rx, ry, rxx, rxy, ryy = np.moveaxis(parts_r, -1, 0)
    ref = np.median(np.sqrt(np.maximum(beta ** 2 * rxx - 2 * beta * rxy + ryy, 1e-300)), axis=(1, 2))[:, None, None]
    n = np.sqrt(np.maximum(beta ** 2 * xx - 2 * beta * xy + yy, 1e-300)) / ref
    s = (beta * ux - uy) / ref
    return n, s


def place(real: float, span: float, var: float):
    return (real - span) / (var - span) if var != span else None


def main(argv=None) -> int:
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from trackC_writeup.c4_read import load_local
    from trackC_writeup.x19a import _snapshot
    res = {"code": code_sha(), "read": "x19a3 reading.json", "post_hoc": "challenge-pr #488 round 4, finding 1",
           "seeds": {}}
    for run in x.RUNS:
        r = x.load(run)
        mask = xp.turned(run, x.STEP)
        a_real, _, var = x.real_of(r, mask)
        model = load_local(_snapshot(run, x.STEP), "cpu")
        n, s = real_size(model, r["pcs"], mask)
        del model
        err = float(np.abs(-s / n - a_real).max())          # known answer: a = −s / n, the stored record's a
        if err > xp.A_TOL:
            raise x.Refused(f"{run}: −s/n against the stored a(PC_k): {err:.2e}")
        target = float(np.median(a_real[:, :, 0]))
        refs = x.plant_parts(run, r, mask, 0)
        out = {}
        for name, (qn, qs) in (("real", (n, s)),
                               *((k, plant_size(*refs[k], x.plant_a(*refs[k], target)[2])) for k in ("span", "var"))):
            out[name] = {"slope_ln_n": float(np.median(x.slopes(np.log(qn), var))),
                         "slope_s": float(np.median(x.slopes(qs, var))),
                         "n_median_by_k": np.median(qn, (0, 1)).tolist(), "s_median_by_k": np.median(qs, (0, 1)).tolist()}
        out["lambda_ln_n"] = place(*(out[k]["slope_ln_n"] for k in ("real", "span", "var")))
        out["lambda_s"] = place(*(out[k]["slope_s"] for k in ("real", "span", "var")))
        out["n_heads"] = int(mask.sum())
        res["seeds"][run] = out
        print(json.dumps({run: {k: out[k] for k in ("lambda_ln_n", "lambda_s")},
                          "real": {k: round(out["real"][k], 4) for k in ("slope_ln_n", "slope_s")},
                          "span": {k: round(out["span"][k], 4) for k in ("slope_ln_n", "slope_s")},
                          "var": {k: round(out["var"][k], 4) for k in ("slope_ln_n", "slope_s")}}), flush=True)
    write_record(x.OUT / "beside_size.json", res, require=(("seeds",),))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
