"""C8′ (s3x), beside, post hoc (`/challenge-pr` on #492, finding 1): the **actual** loss change of one bumped step,
L(w₀ − η d_X) − L(w₀), at A0's 256 weights on U2's 64 held rows, for the six states. K3 (the frozen candidate) is its
second-order model, which the review showed is far outside its range at ‖η d‖ ≈ 4. Description only: the six S values
were known before this was written, so it cannot be a reading or nominate a candidate; the frozen read stands.

Same inputs as `c8ps3x.run` (weights, rows, states, d via `c8ps3x.load_state` / `directions`, unchanged); fp32, no
grad. Also at A0's own rate (1.58 × `lr_pythia(256)`) and at η/100 (where K3's model should hold: its known answer,
reported, not gated).

    METS_DATA=<main>/data python -m trackC_writeup.c8ps3x_beside      # GPU, ≈ 3 min
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8ps3x as x


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps3x_beside.py").read_bytes()).hexdigest()[:12]


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import torch.nn.functional as F
    from core.records import write_record
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_train as pt
    from trackC_writeup import c8_sharp as cs
    from trackC_writeup import c8ps3f_beside as fb
    from trackC_writeup import c8ps3v_train as tv
    torch_, device = ct._torch()
    out = x._data() / x.OUT_REL
    read = json.loads((out / "read.json").read_text())
    eta, eta_a0 = tv.FACTOR * ct.PEAK, tv.FACTOR * ct.lr_pythia(256)
    m = cr.load_local(ct.ckpt_dir(pt.C4_ROOT, "A0", 256), device)
    named = [(n, tuple(p.shape)) for n, p in m.named_parameters()]
    params = [p for _, p in m.named_parameters()]
    opt_names = fb.optimizer_names(m, ct.make_opt(m))
    xb, xsha = cs.held_batch(device, x.BIG_ROWS)
    w0 = [p.detach().clone() for p in params]

    @torch.no_grad()
    def loss() -> float:
        tot = 0.0
        for k in range(xb.shape[0]):
            r = xb[k:k + 1]
            lg = m(input_ids=r[:, :-1]).logits.float()
            tot += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), r[:, 1:].reshape(-1))) / xb.shape[0]
        return tot

    @torch.no_grad()
    def at(d, step) -> float:
        for p, a, t in zip(params, w0, d):
            p.copy_(a - step * t)
        v = loss()
        for p, a in zip(params, w0):
            p.copy_(a)
        return v

    L0 = loss()
    res = {"design": x.DESIGN, "post_hoc": "challenge-pr #492 finding 1", "code": code_sha(), "c8ps3x": x.code_sha(),
           "batch_sha256": xsha, "L0": L0, "eta": eta, "eta_a0": eta_a0, "states": {}}
    for s in x.STATES:
        opt, info = x.load_state(s)
        dn, _, _ = x.directions(opt, opt_names, named)
        del opt
        d = [torch.from_numpy(dn[n]).float().to(device) for n, _ in named]
        del dn
        rec = read["table"][s]
        r = {"S": read["S"][s], "dL": at(d, eta) - L0, "dL_eta_a0": at(d, eta_a0) - L0, "dL_eta_100": at(d, eta / 100) - L0,
             "K3": rec["K3"], "sha256": info["sha256"]}
        # K3's own model at η/100 (from the scored record's scalars): −(η/100) gᵀd + ½ (η/100)² dᵀHd
        sr = json.loads((out / f"{s}.json").read_text())
        r["K3_eta_100"] = -(eta / 100) * sr["gd"] + 0.5 * (eta / 100) ** 2 * sr["dHd"]
        r["step_norm"] = eta * sr["d_norm"]
        res["states"][s] = r
        print(json.dumps({"state": s, **{k: r[k] for k in ("S", "dL", "dL_eta_a0", "dL_eta_100", "K3_eta_100", "K3")}}),
              flush=True)
        del d
        torch.cuda.empty_cache()
    S = [res["states"][s]["S"] for s in x.STATES]
    res["rho_six"] = {k: x.spearman([res["states"][s][k] for s in x.STATES], S)[0]
                      for k in ("dL", "dL_eta_a0", "dL_eta_100")}
    res["rho_four"] = {k: x.spearman([res["states"][s][k] for s in x.REBUILT], [res["states"][s]["S"] for s in x.REBUILT])[0]
                       for k in ("dL", "dL_eta_a0", "dL_eta_100")}
    res["orders_if_it_were_scored"] = {k: x.orders(v) for k, v in res["rho_six"].items()}
    write_record(out / "beside_dL.json", res, require=(("states",), ("rho_six",)))
    print(json.dumps({k: res[k] for k in ("L0", "rho_six", "rho_four")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
