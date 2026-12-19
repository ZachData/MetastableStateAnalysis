"""X19a⁗ beside, post hoc (`/challenge-pr` round 4 on #489, findings 2 and 3). Description; no label moves.

(2) The depth weighted by each PC's variance share (the data's own measure): the cumulative share carried by PCs 1–10,
1–50, 1–100 of PCs 1–200, weighted and unweighted. (3) A planted span whose edge is sharp in a basis shared across
prompts (the top-r eigenvectors of the other six prompts' mean top-r projector), read on the left-out prompt's PCs
through the same rule; seed 0 only.

    METS_DATA=<main>/data python -m trackC_writeup.x19a4_r4      # CPU, ≈ 3 min
"""
from __future__ import annotations

import hashlib
import sys

import numpy as np

from core.records import write_record
from trackC_writeup import x19a3, x19a4 as m, x19p_pc as xp


def main() -> int:
    from trackC_writeup.x19a import directions
    run = "pythia-410m"
    r = m.load(m.OUT, run)
    heads = r["heads"]
    d = r["a_r"][:, :, None] - r["a_pc"]
    sv = np.load(x19a3.svd_path(run))
    P = d.shape[1]
    W = np.zeros_like(d)
    for i, (li, h) in enumerate(heads):
        for p in range(P):
            S = sv[f"S_{p}_{li}"].astype(float)
            W[i, p] = (S[:m.K_ALL] ** 2) / (S ** 2).sum()
    cum = np.cumsum(np.clip(np.median((d * W).reshape(-1, m.K_ALL), 0), 0, None))
    cum /= cum[-1]
    uw = np.cumsum(np.clip(np.median(d.reshape(-1, m.K_ALL), 0), 0, None))
    uw /= uw[-1]
    res = {"code": hashlib.sha256((xp.REPO / "trackC_writeup/x19a4_r4.py").read_bytes()).hexdigest()[:12],
           "x19a4_meas": m.meas_sha(), "post_hoc": "challenge-pr round 4 on #489, findings 2 and 3",
           "weighted_cum_10_50_100": [float(cum[k - 1]) for k in (10, 50, 100)],
           "unweighted_cum_10_50_100": [float(uw[k - 1]) for k in (10, 50, 100)],
           "var_share_1_10_50_200": [float(np.median(W[:, :, :k].sum(-1))) for k in (10, 50, 200)], "lopo": {}}
    target = float(np.median(r["a_pc"][:, :, 0]))
    rng = np.random.default_rng(7)
    Vr = directions(1024)
    layers = sorted({int(li) for li, _ in heads})
    U_all = {li: [m.directions_of(sv, p, li) for p in range(P)] for li in layers}
    for rank in (10, 30, 50):
        span = {}
        for li in layers:
            for p in range(P):
                Pm = sum(U_all[li][q][:, :rank] @ U_all[li][q][:, :rank].T for q in range(P) if q != p) / (P - 1)
                span[(li, p)] = np.linalg.eigh(Pm)[1][:, -rank:]
        pu, pr = [], []
        for li, h in heads:
            A, B = xp.gaussian_head(1024, x19a3.DH, np.random.default_rng([m.SEED, 0, 1, int(li), int(h)]))
            yR = A @ (B @ Vr)
            ru, rr = [], []
            for p in range(P):
                Pr, U = span[(int(li), p)], U_all[int(li)][p]
                ru.append(xp.cos_parts(U, Pr @ (Pr.T @ U), A @ (B @ U)))
                rr.append(xp.cos_parts(Vr, Pr @ (Pr.T @ Vr), yR))
            pu.append(ru)
            pr.append(rr)
        pu, pr = np.array(pu), np.array(pr)
        beta = xp.match_beta(target, lambda b: float(np.median(xp.a_of_beta(pu[:, :, 0], b))))
        dd = np.median(xp.a_of_beta(pr, beta), -1)[:, :, None] - xp.a_of_beta(pu, beta)
        rc = m.rho_ci(dd, m.BLOCKS, rng, n=500)
        bes = m.rho_ci(dd, ((0, 10),) + m.BESIDE, rng, n=200)
        res["lopo"][str(rank)] = {"label": m.seed_label(rc["delta_ref_ci"], rc["rho_ci"]), "rho": rc["rho"],
                                  "beside_rho": bes["rho"]}
        print(rank, res["lopo"][str(rank)]["label"], [round(x, 3) for x in rc["rho"]], [round(x, 3) for x in bes["rho"]], flush=True)
    write_record(m.OUT / "beside_r4.json", res, require=(("lopo",),))
    print(res["weighted_cum_10_50_100"], res["unweighted_cum_10_50_100"], res["var_share_1_10_50_200"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
