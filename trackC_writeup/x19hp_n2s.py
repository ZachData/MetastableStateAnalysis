"""X19h′ beside, post hoc (`/challenge-pr` round 3 on #489, finding 1): N2 size-matched.

N2 (the flip on other same-layer heads) edits 1.4–2× more than the flip at every step, because the copying heads are
less repulsive than random heads from 3000 (X19h). Here each N2 draw's per-head edit K′ − K is scaled by one factor
α = edit_sum(flip) / edit_sum(draw), so the draw's summed relative edit equals the flip's (a partial flip of other
heads). Steps 3000, 4000, 5000; both sets; same draws. No label moves (the frozen rule is `x19hp.read`'s).

    METS_DATA=<main>/data python -m trackC_writeup.x19hp_n2s     # GPU, ≈ 3 min
"""
from __future__ import annotations

import hashlib
import json
import sys

import numpy as np

from core.records import write_record
from trackB_circuit.b2a import REPO
from trackC_writeup import x19h
from trackC_writeup import x19hp as hp


def scaled_cores(frames, arms, which, alpha):
    """Per-layer cores: K + α (K′ − K) on ``which`` (K′ the flip), base elsewhere; and the summed relative edit."""
    out, tot = [], 0.0
    for l, row in enumerate(frames):
        cs = []
        for h, f in enumerate(row):
            if (l, h) in which:
                M = f["K"] + alpha * (arms[(l, h)]["Kp"] - f["K"])
                tot += float(np.linalg.norm(M - f["K"]) / np.linalg.norm(f["K"]))
                cs.append(M)
            else:
                cs.append(f["K"].copy())
        out.append(np.stack(cs))
    return out, tot


def main() -> int:
    import gc
    import torch
    from trackS_subspace import s2
    from trackC_writeup import c10_u3_run as u3
    out = hp.OUT
    sets = hp.set_members(out)
    items = x19h.ioi_set()
    res = {"code": hashlib.sha256((REPO / "trackC_writeup/x19hp_n2s.py").read_bytes()).hexdigest()[:12],
           "x19hp_meas": hp.meas_sha(), "post_hoc": "challenge-pr round 3 on #489, finding 1", "steps": {}}
    for step in hp.READ_STEPS:
        rec = json.loads((out / f"step{step}.json").read_text())
        model, tok = s2.load(step)
        enc = hp.encode(tok, items)
        heads = s2.Heads(model)
        arms = {(l, h): u3.arm_head(f) for l, h, f in heads.each()}
        hook = s2.Hook(model, heads)
        row = {}
        try:
            base = hp.ld_pass(model, tok, items, enc)
            if abs(base["ld"].mean() - rec["base"]["mean_ld"]) > 1e-4:
                raise SystemExit(f"step {step}: hooked base {base['ld'].mean()} against the record's {rec['base']['mean_ld']}")
            for nm, m in sets.items():
                target = rec["configs"][f"{nm}/t"]["edit_sum"]
                ds, eds = [], []
                for i, d in enumerate(hp.rnd_draws(m, nm)):
                    alpha = target / rec["configs"][f"{nm}/n2_{i}"]["edit_sum"]
                    cores, tot = scaled_cores(heads.frames, arms, set(d), alpha)
                    hook.set(cores)
                    r = hp.ld_pass(model, tok, items, enc)
                    ds.append(float(r["ld"].mean() - base["ld"].mean()))
                    eds.append(tot)
                hook.set(heads.cores("base")[0])
                dt = rec["configs"][f"{nm}/t"]["delta"]
                row[nm] = {"delta_t": dt, "edit_t": target, "n2s": ds, "n2s_edit": [min(eds), max(eds)],
                           "n2s_q": [min(ds), float(np.median(ds)), max(ds)], "rank": int(sum(x < dt for x in ds)),
                           "beside_label": hp.label(dt, ds)}
        finally:
            hook.close()
        res["steps"][str(step)] = row
        print(json.dumps({"step": step, **{k: (round(v["delta_t"], 3), [round(x, 3) for x in v["n2s_q"]], v["rank"],
                                               v["beside_label"]) for k, v in row.items()}}), flush=True)
        del model, heads, arms
        gc.collect()
        torch.cuda.empty_cache()
    write_record(out / "beside_n2s.json", res, require=(("steps",),))
    return 0


if __name__ == "__main__":
    sys.exit(main())
