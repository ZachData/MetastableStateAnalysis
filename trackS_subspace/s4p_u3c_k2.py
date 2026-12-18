"""S4′ U3c, K2 for its plants (`/challenge-pr` round 3 on #488, finding 3): U3c's plant passes went through U3's item
pass with ``plant=None``, so U3's K2 (a planted head's pattern = softmax of its planted score) never ran. This runs it:
every head of layers 1–3, both kinds (C_emb, C_wr), on 4 of U3's items at Tu4 plain s0's last step, against
`s4p_u3c.forward_src` (the code that made `plants_src.json`). Tolerance U3's K2_TOL (1e-12). Also checks that the plant
moved the pattern (max change > 1e-6), which the cover check could not show. Written 2026-12-18 after U3c's output.

    METS_REPO=$PWD METS_DATA=<main>/data HF_HOME=<HDD_1TB>/mets_data/hf python -m trackS_subspace.s4p_u3c_k2
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from trackS_subspace import s4p_u3 as u3
from trackS_subspace import s4p_u3c as c

RUN = Path("/run/media/system/WDS_500/Mets_hdd_storage/s4p/runs/Tu4_plain_s0")
OUT = Path("/run/media/system/WDS_500/Mets_hdd_storage/s4p/u3/2026-12-18/Tu4_plain_s0/plants_src_k2.json")
N_ITEMS = 4


def main() -> int:
    import torch
    from core.records import write_record
    torch_, device, cfg, lhash, items, ids, grid, L = u3._items(RUN)
    w = u3._weights(RUN, int(grid[-1]), None, cfg["arm"], device)
    H = w["blocks.0.attn.W_Q"].shape[0]
    worst_k2, least_move, rows = 0.0, float("inf"), []
    with torch.no_grad():
        for p in items[:N_ITEMS]:
            x = torch.tensor(ids[p], device=device)
            A0, _, _ = c.forward_src(w, x, None)
            n = A0.shape[-1]
            causal = torch.ones(n, n, dtype=torch.bool, device=device).tril()
            for kind in ("E", "W"):
                for l in u3.PLANT_LAYERS:
                    for g in range(H):
                        keep: dict = {}
                        A, _, _ = c.forward_src(w, x, (l, g, kind), keep)
                        hh, hE, hW = keep[l]
                        M, u = c._Mu(w, l, g)
                        _, CE, CW = c.content_parts(hh, hE, hW, M, u)
                        S = (CE if kind == "E" else CW) / math.sqrt(w[f"blocks.{l}.attn.W_Q"].shape[-1])
                        ref = torch.softmax(torch.where(causal, S, torch.tensor(-torch.inf, device=device)), -1)
                        k2 = float((ref - A[l, g]).abs().max())
                        mv = float((A[l, g] - A0[l, g]).abs().max())
                        worst_k2, least_move = max(worst_k2, k2), min(least_move, mv)
                        rows.append({"item": p, "kind": kind, "layer": l, "head": g, "k2": k2, "moved": mv})
    res = {"code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12], "u3c_code": c.code_sha(),
           "k2_max": worst_k2, "k2_tol": u3.K2_TOL, "moved_min": least_move, "rows": rows,
           "pass": worst_k2 <= u3.K2_TOL and least_move > 1e-6}
    write_record(OUT, res, require=["rows"])
    print(json.dumps({k: res[k] for k in ("u3c_code", "k2_max", "moved_min", "pass")}))
    return 0 if res["pass"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
