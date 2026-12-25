"""C8′ (c) beside, post hoc (after the first state's output: `embed_in` held 99.9 % of u and the 64-row λ_P was half the
32-row one). Description; no label moves. Per state: which `embed_in` rows carry the top Ritz vector, their token's count
in U2's 32 rows and in the next 32, and their √v̂ against the model's median.

    METS_DATA=<main>/data python -m trackC_writeup.c8p_c_rows    # GPU, ≈ 1 min a state
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

from core.records import write_record
from trackA_force.a1a import REPO
from trackC_writeup import c8_sharp as cs
from trackC_writeup import c8_train as t8
from trackC_writeup import c8p_c as c

TOP = 5


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c4_train as ct
    torch, device = ct._torch()
    x32, _ = cs.held_batch(device)
    x64, _ = cs.held_batch(device, c.BIG_ROWS)
    ids_a = x32[:, :-1].cpu().numpy()                 # the inputs the loss reads (first CTX of each row)
    ids_b = x64[32:, :-1].cpu().numpy()
    res = {"code": hashlib.sha256((REPO / "trackC_writeup/c8p_c_rows.py").read_bytes()).hexdigest()[:12],
           "c8p_c": c.code_sha(), "post_hoc": True, "states": {}}
    for arm, step in c.STATES:
        m = cr.load_local(ct.ckpt_dir(c.ROOT, arm, step), device)
        for p in m.parameters():
            p.requires_grad_(True)
        names = [n for n, _ in m.named_parameters()]
        vf = t8.v_path(c.ROOT, arm, step)
        d, _, _ = cs.precond_d(m, vf)
        sq, zero = c.v_hat(vf, names, device)
        med = float(np.median(torch.cat([s[~z].flatten() for s, z in zip(sq, zero)]).double().cpu().numpy()))
        op, params = cs.hvp_fn(m, x32)
        r0, u = c.lanczos_vec(cs.precond_op(op, d), params)
        ei = names.index("gpt_neox.embed_in.weight")
        row_mass = (u[ei].double() ** 2).sum(1).numpy()
        top = np.argsort(row_mass)[::-1][:TOP]
        sqe = sq[ei].double().cpu().numpy()
        res["states"][f"{arm} {step}"] = {
            "mu": r0["mu"], "embed_in_mass": float(row_mass.sum()),
            "top_rows": [{"token": int(t), "mass": float(row_mass[t]), "count_rows_0_32": int((ids_a == t).sum()),
                          "count_rows_32_64": int((ids_b == t).sum()),
                          "rows_0_32_with_it": int((ids_a == t).any(1).sum()),
                          "sqrt_vhat_row_median_over_model_median": float(np.median(sqe[t]) / med)} for t in top]}
        print(json.dumps({f"{arm} {step}": [(x["token"], round(x["mass"], 3), x["count_rows_0_32"], x["count_rows_32_64"],
                                             round(x["sqrt_vhat_row_median_over_model_median"], 3))
                                            for x in res["states"][f"{arm} {step}"]["top_rows"][:3]]}), flush=True)
        del m, params, d, sq, zero, u
        torch.cuda.empty_cache()
    write_record(c.OUT / "beside_rows.json", res, require=(("states",),))
    return 0


if __name__ == "__main__":
    sys.exit(main())
