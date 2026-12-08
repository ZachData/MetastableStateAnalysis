"""C8′ (s2⁶) (`design-C8ps3.md` "(s2⁶)"): a longer Lanczos run to resolve the Hessian's bulk.

(s2⁗), (s2⁵): at m = 40 nearly all of a probe's weight sits on one to three Ritz values that lump the
bulk near 0. Here m = 150 *without* reorthogonalisation (three vectors in memory, where full
reorthogonalisation at m = 150 would hold 150 × 70M floats ≈ 42 GB); Gauss quadrature on the
tridiagonal stays accurate in finite precision (lost orthogonality duplicates converged extremes,
"ghosts", which split their weight without moving the density). Same probe (seed 0), batch and
states as (s2″), so the first steps reproduce `slq.jsonl`'s α, β (the check).

    python -m trackC_writeup.c8ps2s slq --out <slq dir>       # GPU, ≈ 15 min a state
    python -m trackC_writeup.c8ps2s read --slq <slq dir>      # CPU, seconds

Read (fixed in the design): per state the Gaussian-smoothed density (bandwidth σ = 0.01) of the Ritz
values with their weights; its negative share beyond |λ| > δ for δ in DELTAS, η₋, the number of Ritz
values in [−0.1, 0.1]; per pair and δ whether the arm's share is below or above the twin's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

M_LONG, SIGMA, SEED = 150, 0.01, 0
DELTAS = (0.01, 0.02, 0.05, 0.1)
JOBS = (("T", 272), ("E", 272), ("T", 288), ("E", 288))
PAIRS = ((("T", 272), ("E", 272)), (("T", 288), ("E", 288)))
N_CHECK = 10                                   # α_0..α_9, β_0..β_8 against slq.jsonl
TOL_CHECK = 1e-3                               # relative; float32 HVPs, same probe and batch


class C8ps2sRefused(RuntimeError):
    pass


def lanczos_plain(op, like, m: int = M_LONG, seed: int = SEED):
    """m steps of the three-term recurrence from (s2″)'s Rademacher probe, no reorthogonalisation."""
    import torch
    g = torch.Generator().manual_seed(seed)
    shapes, sizes = [t.shape for t in like], [t.numel() for t in like]
    dev = like[0].device
    v = torch.randint(0, 2, (sum(sizes),), generator=g).float() * 2 - 1
    v = (v / v.norm()).to(dev)
    v_prev, b_prev = torch.zeros_like(v), 0.0

    def unflat(f):
        return [c.reshape(s) for c, s in zip(torch.split(f, sizes), shapes)]
    al, be = [], []
    for j in range(m):
        w = torch.cat([x.detach().reshape(-1) for x in op(unflat(v))]).float()
        a = float(w @ v)
        al.append(a)
        w = w - a * v - b_prev * v_prev
        b = float(w.norm())
        if j == m - 1 or b < 1e-10:
            break
        be.append(b)
        v_prev, v, b_prev = v, w / b, b
    return al, be


def ritz(alpha, beta):
    T = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
    th, Y = np.linalg.eigh(T)
    return th, Y[0, :] ** 2


def stats(alpha, beta) -> Dict[str, float]:
    th, w = ritz(alpha, beta)
    out = {"top": float(th[-1]), "bottom": float(th[0]), "n_ritz_bulk": int(np.sum(np.abs(th) <= 0.1))}
    a = w * np.abs(th)
    out["eta_neg"] = float(a[th < 0].sum() / a.sum())
    # mass of the σ-smoothed density beyond ±δ: Σ w Φ((−δ − θ)/σ) and Σ w (1 − Φ((δ − θ)/σ))
    Phi = np.vectorize(lambda z: 0.5 * math.erfc(-z / math.sqrt(2)))
    for d in DELTAS:
        neg = float(np.sum(w * Phi((-d - th) / SIGMA)))
        pos = float(np.sum(w * (1 - Phi((d - th) / SIGMA))))
        out[f"nu_neg_s{d}"] = neg / (neg + pos) if neg + pos > 0 else float("nan")
    return out


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def slq(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c8_sharp as sh
    from trackC_writeup import c8ps2 as s2
    out = Path(a.out)
    f = out / "slq_long.jsonl"
    done = {(r["run"], r["step"]) for r in map(json.loads, f.read_text().splitlines()) if r} if f.exists() else set()
    torch_, device = ct._torch()
    x, xh = sh.held_batch(device)
    with f.open("a") as fh:
        for run, s in JOBS:
            if (run, s) in done:
                continue
            ck = s2.run_dir(run) / "ckpt" / f"step{s}"
            m = cr.load_local(ck, device)
            for p in m.parameters():
                p.requires_grad_(True)
            op, params = sh.hvp_fn(m, x)
            t0 = time.time()
            al, be = lanczos_plain(op, params)
            rec = {"run": run, "step": s, "seed": SEED, "ckpt": str(ck), "batch_sha256": xh, "code": code_sha(),
                   "m": len(al), "alpha": al, "beta": be, **stats(al, be), "seconds": round(time.time() - t0, 1)}
            fh.write(json.dumps(rec) + "\n")  # json-writer: per-state SLQ JSONL, read back by `read`
            fh.flush()
            print(json.dumps({k: rec[k] for k in ("run", "step", "m", "top", "bottom", "n_ritz_bulk", "eta_neg",
                                                 "seconds")}), flush=True)
            del m, op, params
            torch.cuda.empty_cache()
    return 0


def read_body(long_rows: Dict, short_rows: Dict) -> dict:
    checks, states = {}, {}
    for run, s in JOBS:
        L, S = long_rows[(run, s)], short_rows[(run, s)]
        rel = max(abs(x - y) / max(abs(y), 1e-12) for x, y in
                  zip(L["alpha"][:N_CHECK] + L["beta"][:N_CHECK - 1], S["alpha"][:N_CHECK] + S["beta"][:N_CHECK - 1]))
        checks[f"first_steps_{run}{s}"] = bool(rel <= TOL_CHECK and L["batch_sha256"] == S["batch_sha256"])
        checks[f"top_{run}{s}"] = bool(abs(L["top"] - S["top"]) <= 0.03 * abs(S["top"]))
        st = stats(L["alpha"], L["beta"])
        st["first_steps_max_rel"] = rel
        st["n_ritz_bulk_m40"] = int(np.sum(np.abs(ritz(S["alpha"], S["beta"])[0]) <= 0.1))
        states[f"{run}{s}"] = st
    pairs = {}
    for (tr, ts), (ar, as_) in PAIRS:
        t, e = states[f"{tr}{ts}"], states[f"{ar}{as_}"]
        pairs[f"{ar}{as_}/{tr}{ts}"] = {k: ("arm below" if e[k] < t[k] else "arm above" if e[k] > t[k] else "equal")
                                        for k in [f"nu_neg_s{d}" for d in DELTAS] + ["eta_neg", "bottom"]}
    return {"pass": all(checks.values()), "checks": checks, "states": states, "pairs": pairs}


def read(a) -> int:
    from core.records import write_record
    d = Path(a.slq)
    load = lambda n: {(r["run"], r["step"]): r for r in map(json.loads, (d / n).read_text().splitlines()) if r}
    long_rows, short_rows = load("slq_long.jsonl"), load("slq.jsonl")
    missing = [j for j in JOBS if j not in long_rows]
    if missing:
        raise C8ps2sRefused(f"missing long runs: {missing}")
    body = read_body(long_rows, short_rows)
    rec = {"design": "trackC_writeup/design-C8ps3.md (s2⁶)", "code": code_sha(), "m": M_LONG, "sigma": SIGMA,
           "inputs": {n: hashlib.sha256((d / n).read_bytes()).hexdigest()[:12] for n in ("slq.jsonl", "slq_long.jsonl")},
           **body}
    write_record(d / "long_reading.json", rec, require=["states"])
    print(json.dumps({"pass": body["pass"], "pairs": body["pairs"]}, ensure_ascii=False))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8ps2s")
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("slq")
    q.add_argument("--out", required=True)
    r = sub.add_parser("read")
    r.add_argument("--slq", required=True)
    a = ap.parse_args(argv)
    return {"slq": slq, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
