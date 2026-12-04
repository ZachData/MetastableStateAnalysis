"""P-ST1's readability from the real clouds' spectra (B-pre's two Parked items; STATE Blocked 212 (6)).

`p7_motifs/status-7.md` "B-pre (2026-10-13)" left `P-ST1`'s readability open on two items:

(a) Its informative rate on a synthetic cloud with the REAL clouds' spectrum, token count and
    `dim U_pos`. The ratio-to-rate table B-pre quoted (0.71 / 0.32 / 0.03 at ratio 1.5 / 2 / 3)
    was measured on small flat synthetic clouds (`tools/calibrate_steering_sign.py`, d 160,
    n 64, 16 occupied dimensions) and extrapolated to 410m's cells (d 1024, n 465, effective
    rank 100-170, a decaying spectrum).
(b) The same ratio, `dim U_pos` / raw effective rank of the centred cloud, on the 8 long passages
    (1,032-2,041 tokens), to see whether more tokens lift the rank cap.

WHY A REAL CELL ENTERS ONLY THROUGH ITS SINGULAR VALUES. The gate's per-pair statistic is
D = sign(dER_neg) - sign(dER_pos), where dER is the change in raw effective rank when alpha*v is
added to every row of the centred cloud B, with alpha = 0.2 x spread. Every piece is invariant
under a rotation applied to B, U_pos and U_neg together. So once the subspaces are synthetic,
the cloud's own directions carry nothing, and a cell is (its centred singular values, n, d,
dim U_pos). A placement then says where the cloud's directions sit relative to the split:

- "aligned": the cloud's largest directions inside U_pos, the rest in U_neg. The calibration's
  H1 family ("pos"), and the most favourable case for the predicted sign.
- "random": the cloud's directions uniformly random against the split (an H0 reference).

THE FAST PATH IS EXACT. B is centred, so (B + 1 alpha v^T)^T (B + 1 alpha v^T) =
B^T B + n alpha^2 v v^T. In the basis of B's right singular vectors plus the part of v outside
them, that is diag(s^2, 0) + n alpha^2 z z^T, with z = (R^T v, |v - R R^T v|): one eigen-solve of
size r + 1 per arm instead of an SVD of n x d. Checked against `steering_gate.pair_statistic` on
explicit clouds before the sweep (`--check-only` runs only that).

Tier 1, synthetic: no vector is injected into a real activation, no gate statistic is computed
on real data, nothing is scored. The ratio in (b) is B-pre's producer's quantity on new inputs.

    python tools/run/p_st1_readability.py --data <main>/data --long <long8 dir> --out <json>
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("METS_REPO", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(REPO))

from core.records import write_record  # noqa: E402
from p7_motifs import steering_gate as sg  # noqa: E402
from tools.run.b_pre_check import RUNS, STEPS, V1_SCORED  # noqa: E402

#: Pairs per cell per placement. Placed: the rate's SE is <= 0.08 at 40 pairs, and a
#: summary bin pools 30+ cells; the table being checked was read at 200 trials per row.
N_PAIRS = 40
#: The table B-pre extrapolated (`claims/calibration/steering_sign.json` "dimension_cliff",
#: informative rate by ratio), quoted to compare against, not re-derived here.
TABLE = {1.5: 0.71, 2.0: 0.32, 3.0: 0.03}
#: Ratio bins for the summary; edges placed at the table's ratios.
BINS = (0.0, 1.5, 2.0, 3.0, 4.0, 6.0, np.inf)
_SEED = 20261204


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:12]


def _er_from_eigs(lam, torch):
    """The gate's raw effective rank (`core.metrics.effective_rank`) from squared singular values."""
    lam = torch.clamp(lam, min=0.0)
    p = lam / lam.sum(dim=-1, keepdim=True)
    p = torch.clamp(p, min=1e-12)
    return torch.exp(-(p * torch.log(p)).sum(dim=-1))


def cell_D(s: np.ndarray, n: int, k: int, d: int, placement: str, n_pairs: int,
           rng: np.random.Generator, device: str):
    """D for `n_pairs` pairs on a cloud with singular values `s` (descending), by the fast path.

    Returns (D, v_pos, v_neg, R) with the vectors in the d-dimensional frame where U_pos is the
    first k coordinates and U_neg the rest, so `check` can rebuild the explicit cloud."""
    import torch
    s = np.asarray(s, dtype=np.float64)
    r = s.size
    s2 = s ** 2
    alpha = 0.2 * np.sqrt(s2.sum() / n)                 # ALPHA_SPREAD_FRACTION x spread
    c = n * alpha ** 2
    if placement == "aligned":
        R = np.eye(d)[:, :r]                             # cloud direction i = coordinate i
    elif placement == "random":
        R = np.linalg.qr(rng.normal(size=(d, r)))[0]
    else:
        raise ValueError(placement)
    vp = np.zeros((n_pairs, d))
    vn = np.zeros((n_pairs, d))
    g = rng.normal(size=(n_pairs, k))
    vp[:, :k] = g / np.linalg.norm(g, axis=1, keepdims=True)
    g = rng.normal(size=(n_pairs, d - k))
    vn[:, k:] = g / np.linalg.norm(g, axis=1, keepdims=True)
    t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)  # noqa: E731
    Rt, base = t(R), t(np.concatenate([s2, [0.0]]))
    er0 = _er_from_eigs(t(s2)[None, :], torch)[0]
    dER = []
    for V in (vp, vn):
        Vt = t(V)
        a = Vt @ Rt                                      # (pairs, r): R^T v
        w = torch.sqrt(torch.clamp(1.0 - (a ** 2).sum(1), min=0.0))
        z = torch.cat([a, w[:, None]], dim=1)            # (pairs, r + 1)
        M = torch.diag_embed(base.expand(len(V), -1)) + c * z[:, :, None] * z[:, None, :]
        lam = torch.linalg.eigvalsh(M)
        dER.append((_er_from_eigs(lam, torch) - er0).cpu().numpy())
    D = np.sign(dER[1]) - np.sign(dER[0])
    return D, vp, vn, R


def check(device: str, rng: np.random.Generator) -> dict:
    """The fast path against `steering_gate.pair_statistic` on explicit clouds (both placements)."""
    rows = []
    # Spike spectra (m directions at sqrt(10) over a unit floor, the calibration's concentration
    # 3), with k near m so that many pairs are informative, and one decaying spectrum.
    for n, d, k, m in ((60, 96, 12, 8), (60, 96, 24, 8), (130, 96, 16, 12), (60, 96, 40, 0)):
        r = min(n - 1, d)
        s = (np.where(np.arange(r) < m, np.sqrt(10.0), 1.0) if m
             else np.exp(-0.05 * np.arange(r)) * 10.0)
        # An explicit centred cloud with exactly these singular values: L orthonormal and
        # orthogonal to the ones vector, so the gate's centring leaves it unchanged.
        L = np.linalg.qr(np.column_stack([np.ones(n), rng.normal(size=(n, r))]))[0][:, 1:]
        for placement in ("aligned", "random"):
            D, vp, vn, R = cell_D(s, n, k, d, placement, 25, rng, device)
            X = (L * s) @ R.T
            a = 0.2 * sg.population_spread(X)
            Dg = np.array([sg.pair_statistic(X, vp[i], vn[i], a)["D"] for i in range(25)])
            rows.append({"n": n, "d": d, "k": k, "placement": placement,
                         "agree": int((D == Dg).sum()), "of": 25,
                         "n_informative": int((Dg != 0).sum())})
    # Not vacuous: agreement on all-zero D would check nothing.
    return {"rows": rows, "all_agree": all(r["agree"] == r["of"] for r in rows),
            "informative_pairs_checked": int(sum(r["n_informative"] for r in rows))}


#: B-pre's record. Its projector files (`data/phase12/p2_eigenspectra_*/ov_projectors_*.npz`)
#: were no longer on disk on 2026-12-04; `dim U_pos` and `dim U_neg` are traces of
#: weight-only projectors, so they depend on (step, layer) alone, and the record carries them
#: for every cell. Read from there, refused unless constant across the record's prompts.
B_PRE_RECORD = "phase7/b_pre_2026-10-13.json"


def _dims(data: Path, used: dict) -> dict:
    path = data / B_PRE_RECORD
    used["b_pre_record"] = f"data/{B_PRE_RECORD}:{_sha(path)}"
    rec = json.loads(path.read_text())["P-ST1"]
    dims: dict = {}
    for st, block in rec.items():
        for c in block["cells"]:
            key = (int(st), int(c["layer"]))
            val = (int(c["dim_u_pos"]), int(c["dim_u_neg"]))
            if dims.setdefault(key, val) != val:
                raise SystemExit(f"refuse: dim U at {key} differs across prompts in {path}")
    return dims


def _cells(data: Path, long_dir: Path, used: dict, sets=("v1", "long")):
    """Yield (set, step, prompt, layer, X, dim_u_pos, dim_u_neg) over v1's 7 and the long 8."""
    dims = _dims(data, used)
    long_names = sorted({p.name.split("_", 1)[1] for p in long_dir.glob("pythia-410m-step0_*")})
    used["long_passages"] = long_names
    for st in STEPS:
        sources = [("v1", pr, data / f"phase12/{RUNS[st]}/pythia-410m-step{st}_{pr}/activations.npz")
                   for pr in V1_SCORED]
        sources += [("long", nm, long_dir / f"pythia-410m-step{st}_{nm}/activations.npz")
                    for nm in long_names]
        for kind, pr, path in sources:
            if kind not in sets:
                continue
            A = np.load(path)["activations"]
            for L in range(1, A.shape[0]):
                k, kneg = dims[(st, L - 1)]
                yield kind, st, pr, L - 1, A[L - 1].astype(np.float64), k, kneg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--long", type=Path, required=True, help="p1e_long8/<date> run directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="first N cells only (a QUICK slice)")
    ap.add_argument("--sets", default="v1,long", help="which clouds to read: v1, long or both")
    ap.add_argument("--rate-sets", default="v1",
                    help="which sets get the synthetic placements' rates (the rest: ratio only)")
    args = ap.parse_args(argv)
    import torch

    rng = np.random.default_rng(_SEED)
    t0 = time.time()
    chk = check(args.device, rng)
    print(f"fast path vs gate: {chk['rows']}  all agree: {chk['all_agree']}", flush=True)
    if not chk["all_agree"]:
        print("refuse: the fast path disagrees with steering_gate.pair_statistic")
        return 1
    if args.check_only:
        return 0

    used: dict = {}
    cells = []
    sets = tuple(args.sets.split(","))
    rate_sets = tuple(args.rate_sets.split(","))
    for i, (kind, st, pr, layer, X, k, kneg) in enumerate(_cells(args.data, args.long, used, sets)):
        if args.limit and i >= args.limit:
            break
        n, d = X.shape
        C = X - X.mean(0)
        s = torch.linalg.svdvals(torch.as_tensor(C, device=args.device)).cpu().numpy()
        er = float(_er_from_eigs(torch.as_tensor(s ** 2)[None, :], torch)[0])
        row = {"set": kind, "step": st, "prompt": pr, "layer": layer, "n_tokens": n,
               "dim_u_pos": k, "dim_u_neg": kneg, "er_raw_centred": round(er, 3),
               "ratio": round(k / er, 4)}
        if kind in rate_sets:                # (a) is read on B-pre's cells; (b) by default the ratio only
            for placement in ("aligned", "random"):
                D = cell_D(s, n, k, d, placement, N_PAIRS, rng, args.device)[0]
                row[placement] = {"informative_rate": float((D != 0).mean()),
                                  "frac_predicted": float((D == 2).mean()),
                                  "frac_inverted": float((D == -2).mean()),
                                  "mean_D": float(D.mean())}
        cells.append(row)
        if i % 50 == 0:
            print(f"{i:4d} {kind:4s} {st:6d} {pr:22s} L{layer:<2d} n={n} k={k} er={er:.1f} "
                  f"ratio={k / er:.2f} {row.get('aligned', '')}", flush=True)

    summary = {"a_rate_by_ratio_bin": [], "b_ratio_by_set_and_step": []}
    rated = [c for c in cells if "aligned" in c]
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        b = [c for c in rated if lo < c["ratio"] <= hi]
        if not b:
            continue
        summary["a_rate_by_ratio_bin"].append({
            "ratio_bin": f"({lo:g}, {hi:g}]", "n_cells": len(b),
            **{f"{pl}_{m}": float(np.mean([c[pl][m] for c in b]))
               for pl in ("aligned", "random")
               for m in ("informative_rate", "frac_predicted", "frac_inverted")}})
    for kind in ("v1", "long"):
        for st in STEPS:
            r = np.array([c["ratio"] for c in cells if c["set"] == kind and c["step"] == st])
            e = np.array([c["er_raw_centred"] for c in cells if c["set"] == kind and c["step"] == st])
            if r.size:
                summary["b_ratio_by_set_and_step"].append({
                    "set": kind, "step": st, "n_cells": int(r.size),
                    "ratio_min": float(r.min()), "ratio_median": float(np.median(r)),
                    "er_median": float(np.median(e)),
                    "n_ratio_le_1.5": int((r <= 1.5).sum()), "n_ratio_le_2": int((r <= 2).sum()),
                    "n_ratio_le_3": int((r <= 3).sum())})
    rec = {
        "what": "P-ST1 readability from the real clouds' spectra (tier 1, synthetic placements)",
        "producer": "tools/run/p_st1_readability.py",
        "inputs": {**used, "long8": str(args.long), "v1_runs": RUNS},
        "n_pairs_per_cell": N_PAIRS, "seed": _SEED, "device": args.device,
        "sets": list(sets), "rate_sets": list(rate_sets),
        "table_extrapolated_in_b_pre": {str(k): v for k, v in TABLE.items()},
        "fast_path_check": chk,
        "summary": summary,
        "cells": cells,
        "elapsed_s": round(time.time() - t0, 1),
    }
    write_record(args.out, rec, require=["cells", "summary.a_rate_by_ratio_bin",
                                         "summary.b_ratio_by_set_and_step"])
    print(json.dumps(summary, indent=1))
    print(f"wrote {args.out} in {rec['elapsed_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
