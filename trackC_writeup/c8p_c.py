"""C8′ (c): where λ_P's top eigenvector lives, and the settled 2–3× (`design-C8pc.md`, frozen before any output).

    METS_DATA=<main>/data python -m trackC_writeup.c8p_c run    # GPU, ≈ 25 min
    METS_DATA=<main>/data python -m trackC_writeup.c8p_c read   # CPU

Tier 1 at most, description. U2's instrument (`c8_sharp`: operator, batch, preconditioner, Lanczos constants) unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from core.records import write_record
from trackA_force.a1a import DATA, REPO
from trackC_writeup import c8_sharp as cs
from trackC_writeup import c8_sharp_rules as sr
from trackC_writeup import c8_train as t8

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8/u2")
U2_LAM = DATA / "trackC" / "c8" / "2026-11-27-u2" / "lam.jsonl"
OUT = DATA / "trackC" / "c8p" / "2026-12-19-c"
EARLY = (("F2", 20), ("BP2", 257))
SETTLED = (("F2", 128), ("BK2", 384))
BESIDE = (("F2", 4), ("F2", 48), ("BP2", 280))
STATES = EARLY + SETTLED + BESIDE
FLOOR_REL = 0.01                  # placed: √v̂ below 1/100 of the model's median non-zero √v̂
RITZ_MAX = 0.2                    # placed: u read only if its residual is at most this
K1_TOL, K2_TOL = 2e-3, 1e-3
BIG_ROWS = 64


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8p_c.py").read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- pure


def early_label(r_mask: float, m: float | None) -> str:
    if m is None:
        return "partly"
    if r_mask <= 0.5 and m >= 0.5:
        return "instrument's"
    if r_mask >= 0.8 and m <= 0.2:
        return "curvature"
    return "partly"


def settled_label(r_batch: float) -> str:
    if r_batch <= 0.8:
        return "minibatch-inflated"
    if r_batch >= 0.95:
        return "batch-stable"
    return "partly"


def agree(labels: Sequence[str]) -> str:
    return labels[0] if len(set(labels)) == 1 else "mixed"


def group_of(name: str) -> str:
    if "embed_in" in name:
        return "embed_in"
    if "embed_out" in name:
        return "embed_out"
    if "layernorm" in name or "final_layer_norm" in name:
        return "layernorm"
    if ".attention." in name:
        return "attention"
    if ".mlp." in name:
        return "mlp"
    return "other"


# ---------------------------------------------------------------- GPU


def lanczos_vec(op, like, seed: int = sr.SEED, n_min: int = sr.N_MIN, n_max: int = sr.N_MAX, tol: float = sr.CONV_TOL):
    """`c8_sharp.power`'s iteration, step for step, keeping the Lanczos vectors (CPU) to form the top Ritz vector."""
    import torch
    g = torch.Generator().manual_seed(seed)
    v = cs._normed([torch.randn(t.shape, generator=g, dtype=torch.float32).to(t.device) for t in like])
    v_prev, beta, al, be, th, ok_run, conv = None, 0.0, [], [], [], 0, False
    Q = []
    for j in range(1, n_max + 1):
        Q.append([t.detach().cpu() for t in v])
        w = op(v)
        alpha = float(sum((a * b).sum() for a, b in zip(w, v)))
        w = [a - alpha * b for a, b in zip(w, v)]
        if v_prev is not None:
            w = [a - beta * b for a, b in zip(w, v_prev)]
        al.append(alpha)
        bnew = float(sum((a * a).sum() for a in w)) ** 0.5
        T = np.diag(al) + np.diag(be, 1) + np.diag(be, -1)
        ev, evec = np.linalg.eigh(T)
        th.append(float(ev[-1]))
        if len(th) > 1 and abs(th[-1] - th[-2]) <= tol * abs(th[-1]):
            ok_run += 1
        else:
            ok_run = 0
        if (j >= n_min and ok_run >= 2) or bnew <= 1e-12 * max(abs(th[-1]), 1e-30):
            conv = True
            break
        v_prev, v, beta = v, [a / bnew for a in w], bnew
        be.append(bnew)
    s = evec[:, -1]
    u = [sum(float(s[i]) * Q[i][k] for i in range(len(Q))) for k in range(len(like))]
    u = cs._normed(u)
    return {"mu": th[-1], "iters": len(th), "converged": conv}, u


def v_hat(v_file: Path, names: List[str], device):
    import torch
    from safetensors import safe_open
    with safe_open(str(v_file), "pt") as f:
        k = int(f.metadata()["opt_step"])
        vs = [f.get_tensor(n).to(device) for n in names]
    b2 = 1 - sr.BETA2 ** k
    return [torch.sqrt(v / b2) for v in vs], [v == 0 for v in vs]


def one_state(arm: str, step: int, device, x32, x64) -> Dict:
    import torch
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c4_train as ct
    m = cr.load_local(ct.ckpt_dir(ROOT, arm, step), device)
    for p in m.parameters():
        p.requires_grad_(True)
    names = [n for n, _ in m.named_parameters()]
    vf = t8.v_path(ROOT, arm, step)
    d, k, masked = cs.precond_d(m, vf)
    sq, zero = v_hat(vf, names, device)
    nz = torch.cat([s[~z].flatten() for s, z in zip(sq, zero)])
    med = float(np.median(nz.double().cpu().numpy()))          # exact, over every non-zero coordinate
    floor = FLOOR_REL * med
    near = [(~z) & (s < floor) for s, z in zip(sq, zero)]
    epsd = [(~z) & (s < sr.EPS) for s, z in zip(sq, zero)]
    rec = {"arm": arm, "step": step, "opt_step": k, "masked_v0": masked, "median_sqrt_vhat": med, "floor": floor,
           "n_near": int(sum(int(n.sum()) for n in near)), "n_eps": int(sum(int(e.sum()) for e in epsd)),
           "n_near_by_group": {}}
    for nme, n in zip(names, near):
        gk = group_of(nme)
        rec["n_near_by_group"][gk] = rec["n_near_by_group"].get(gk, 0) + int(n.sum())
    t0 = time.time()
    op32, params = cs.hvp_fn(m, x32)
    A = cs.precond_op(op32, d)
    r0, u = lanczos_vec(A, params)
    rec["M0"] = r0
    ug = [t.to(device) for t in u]
    Au = A(ug)
    ray = float(sum((a * b).sum() for a, b in zip(Au, ug)))
    res = float(sum(((a - ray * b) ** 2).sum() for a, b in zip(Au, ug)) ** 0.5) / abs(ray)
    rec["ritz"] = {"rayleigh": ray, "residual": res}
    mass_near = float(sum(float((b[n] ** 2).sum()) for b, n in zip(ug, near)))
    mass_eps = float(sum(float((b[e] ** 2).sum()) for b, e in zip(ug, epsd)))
    by_group: Dict[str, float] = {}
    for nme, b in zip(names, ug):
        by_group[group_of(nme)] = by_group.get(group_of(nme), 0.0) + float((b ** 2).sum())
    rec["mass"] = {"near": mass_near, "eps": mass_eps, "by_group": by_group}
    del ug, Au, u
    d2 = [dd.masked_fill(n, 0.0) for dd, n in zip(d, near)]
    rec["M2"] = cs.power(cs.precond_op(op32, d2), params)
    d3 = [dd.masked_fill(e, 0.0) for dd, e in zip(d, epsd)]
    rec["M2_eps"] = cs.power(cs.precond_op(op32, d3), params) if rec["n_eps"] else rec["M0"]
    op64, _ = cs.hvp_fn(m, x64)
    rec["M3"] = cs.power(cs.precond_op(op64, d), params)
    rec["seconds"] = round(time.time() - t0, 1)
    del m, params, d, d2, d3, sq, zero, near, epsd
    torch.cuda.empty_cache()
    return rec


def run(out: Path) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c4_train as ct
    torch, device = ct._torch()
    out.mkdir(parents=True, exist_ok=True)
    x32, h32 = cs.held_batch(device)
    x64, _ = cs.held_batch(device, BIG_ROWS)
    h64_first = hashlib.sha256(np.ascontiguousarray(x64[:32].cpu().numpy()).tobytes()).hexdigest()
    for arm, step in STATES:
        f = out / f"{arm}_{step}.json"
        if f.exists():
            continue
        rec = one_state(arm, step, device, x32, x64)
        rec.update({"code": code_sha(), "c8_sharp": cs.code_sha(), "batch32": h32, "batch64_first32": h64_first})
        write_record(f, rec, require=(("M0",),))
        print(json.dumps({"arm": arm, "step": step, "M0": rec["M0"]["mu"], "M2": rec["M2"]["mu"], "M3": rec["M3"]["mu"],
                          "near": rec["mass"]["near"], "res": rec["ritz"]["residual"], "n_near": rec["n_near"],
                          "s": rec["seconds"]}), flush=True)


# ---------------------------------------------------------------- read (CPU)


def read(out: Path) -> Dict:
    u2 = {(r["arm"], r["step"]): r for r in map(json.loads, U2_LAM.read_text().splitlines()) if r.get("what") == "pre"}
    res = {"code": code_sha(), "states": {}, "known": {}}
    bad = []
    for arm, step in STATES:
        r = json.loads((out / f"{arm}_{step}.json").read_text())
        ref = u2[(arm, step)]
        k1 = abs(r["M0"]["mu"] - ref["mu"]) / abs(ref["mu"])
        k2 = abs(r["ritz"]["rayleigh"] - r["M0"]["mu"]) / abs(r["M0"]["mu"])
        k3 = r["batch64_first32"] == ref["batch_sha256"] and r["batch32"] == ref["batch_sha256"]
        k4 = all(r[m]["converged"] for m in ("M0", "M2", "M3"))
        res["known"][f"{arm} {step}"] = {"K1": k1, "K2": k2, "K3": k3, "K4": k4}
        if k1 > K1_TOL or k2 > K2_TOL or not k3 or not k4:
            bad.append(f"{arm} {step}")
        th = sr.THRESH
        m = r["mass"]["near"] if r["ritz"]["residual"] <= RITZ_MAX else None
        row = {"lam_over_thresh": {k: r[k]["mu"] / th for k in ("M0", "M2", "M2_eps", "M3")},
               "r_mask": r["M2"]["mu"] / r["M0"]["mu"], "r_mask_eps": r["M2_eps"]["mu"] / r["M0"]["mu"],
               "r_batch": r["M3"]["mu"] / r["M0"]["mu"], "mass_near": r["mass"]["near"], "mass_eps": r["mass"]["eps"],
               "mass_by_group": r["mass"]["by_group"], "ritz_residual": r["ritz"]["residual"], "n_near": r["n_near"],
               "n_near_by_group": r["n_near_by_group"], "n_eps": r["n_eps"]}
        row["mask_label"] = early_label(row["r_mask"], m)
        row["batch_label"] = settled_label(row["r_batch"])
        res["states"][f"{arm} {step}"] = row
    if bad:
        write_record(out / "refused.json", res, require=(("known",),))
        raise Refused(f"known answers fail at {bad}: {res['known']}")
    res["Q1"] = agree([res["states"][f"{a} {s}"]["mask_label"] for a, s in EARLY])
    res["Q2"] = agree([res["states"][f"{a} {s}"]["batch_label"] for a, s in SETTLED])
    write_record(out / "reading.json", res, require=(("states",),))
    print(json.dumps({"Q1": res["Q1"], "Q2": res["Q2"], "states": {k: {kk: (round(v, 3) if isinstance(v, float) else v)
          for kk, v in s.items() if kk in ("r_mask", "r_mask_eps", "r_batch", "mass_near", "ritz_residual", "mask_label",
                                           "batch_label", "n_near")} for k, s in res["states"].items()}}, indent=1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "run":
        run(out)
    else:
        read(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
