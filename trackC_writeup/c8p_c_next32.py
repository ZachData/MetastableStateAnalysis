"""C8′ (c) beside, post hoc (`/challenge-pr` round 5 on #489, finding 5): λ_P on the NEXT 32 of C4's held-out rows
alone (rows 32–64), so a 32-row batch that does not contain U2's is read; all else U2's instrument. Description.

    METS_DATA=<main>/data python -m trackC_writeup.c8p_c_next32    # GPU, ≈ 6 min
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

from core.records import write_record
from trackA_force.a1a import REPO
from trackC_writeup import c8_sharp as cs
from trackC_writeup import c8_sharp_rules as sr
from trackC_writeup import c8_train as t8
from trackC_writeup import c8p_c as c


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c4_train as ct
    torch, device = ct._torch()
    x64, _ = cs.held_batch(device, c.BIG_ROWS)
    xb = x64[32:].contiguous()
    res = {"code": hashlib.sha256((REPO / "trackC_writeup/c8p_c_next32.py").read_bytes()).hexdigest()[:12],
           "batch_next32": hashlib.sha256(xb.cpu().numpy().tobytes()).hexdigest()[:12], "post_hoc": True, "states": {}}
    for arm, step in c.STATES:
        m = cr.load_local(ct.ckpt_dir(c.ROOT, arm, step), device)
        for p in m.parameters():
            p.requires_grad_(True)
        d, _, _ = cs.precond_d(m, t8.v_path(c.ROOT, arm, step))
        op, params = cs.hvp_fn(m, xb)
        r = cs.power(cs.precond_op(op, d), params)
        res["states"][f"{arm} {step}"] = {**r, "over_thresh": r["mu"] / sr.THRESH}
        print(json.dumps({"state": f"{arm} {step}", "over_thresh": round(r["mu"] / sr.THRESH, 2), "conv": r["converged"]}), flush=True)
        del m, params, d
        torch.cuda.empty_cache()
    write_record(c.OUT / "beside_next32.json", res, require=(("states",),))
    return 0


if __name__ == "__main__":
    sys.exit(main())
