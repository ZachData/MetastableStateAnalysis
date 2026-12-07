"""
trackC_writeup/c8ps3s.py — C8′ (s2″)'s SLQ run (`design-C8ps3.md`), with the reorthogonalisation as
two matrix–vector products on one preallocated float32 matrix of the kept vectors (CPU). `c8ps3.lanczos`
converted every kept vector to float64 at every step (≈ 15 min a state; stopped before any row was
written); the statistics and the rule are `c8ps3`'s unchanged.

    python -m trackC_writeup.c8ps3s slq --out <dir>     # ≈ 5 min a state
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Optional, Sequence

from trackA_force.a1a import REPO
from trackC_writeup import c8ps2 as s2
from trackC_writeup import c8ps3 as s3


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps3s.py").read_bytes()).hexdigest()[:12]


def lanczos(op, like, m: int = s3.M_STEPS, seed: int = s3.SEED):
    """As `c8ps3.lanczos` (Rademacher probe, full reorthogonalisation, twice), in float32 with the
    kept vectors as rows of one (m, N) CPU matrix. Returns (alpha, beta)."""
    import torch
    g = torch.Generator().manual_seed(seed)
    shapes, sizes = [t.shape for t in like], [t.numel() for t in like]
    dev = like[0].device
    N = sum(sizes)
    V = torch.empty((m, N), dtype=torch.float32)
    v = torch.randint(0, 2, (N,), generator=g).float() * 2 - 1
    V[0] = v / v.norm()

    def unflat(f):
        return [c.reshape(s).to(dev) for c, s in zip(torch.split(f, sizes), shapes)]
    al, be = [], []
    for j in range(m):
        w = torch.cat([x.detach().reshape(-1) for x in op(unflat(V[j]))]).cpu().float()
        al.append(float(w @ V[j]))
        for _ in range(2):
            w -= V[:j + 1].T @ (V[:j + 1] @ w)
        b = float(w.norm())
        if j == m - 1 or b < 1e-10:
            break
        be.append(b)
        V[j + 1] = w / b
    return al, be


def slq(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c8_sharp as sh
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = a.seeds or [s3.SEED]
    jobs = [j for j in s3.SLQ_JOBS if not a.jobs or f"{j[0]}{j[1]}" in a.jobs]
    f = out / ("slq.jsonl" if seeds == [s3.SEED] else "slq_probes.jsonl")      # (s2‴): extra probes apart
    done = {(r["run"], r["step"], r.get("seed", s3.SEED)) for r in map(json.loads, f.read_text().splitlines()) if r} \
        if f.exists() else set()
    torch, device = ct._torch()
    x, xh = sh.held_batch(device)
    with f.open("a") as fh:
        for (run, s), seed in [(j, sd) for j in jobs for sd in seeds]:
            if (run, s, seed) in done:
                continue
            ck = s2.ORIG["T"] / "ckpt" / "step256" if s == 256 else s2.run_dir(run) / "ckpt" / f"step{s}"
            m = cr.load_local(ck, device)
            for p in m.parameters():
                p.requires_grad_(True)
            op, params = sh.hvp_fn(m, x)
            t0 = time.time()
            al, be = lanczos(op, params, seed=seed)
            st = s3.slq_stats(al, be)
            st["nu_neg_abs01"] = s3.slq_stats(al, be, 0.1 / st["top"])["nu_neg"]
            rec = {"run": run, "step": s, "seed": seed, "ckpt": str(ck), "batch_sha256": xh, "code": code_sha(),
                   "c8ps3": s3.code_sha(), "m": len(al), "alpha": al, "beta": be, **st,
                   "seconds": round(time.time() - t0, 1)}
            fh.write(json.dumps(rec) + "\n")  # json-writer: per-state SLQ JSONL, read back by c8ps3 read
            fh.flush()
            print(json.dumps({k: rec[k] for k in ("run", "step", "top", "bottom", "N_neg", "N_pos", "nu_neg",
                                                 "nu_neg_abs01", "seed", "seconds")}), flush=True)
            del m, op, params
            torch.cuda.empty_cache()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8ps3s")
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("slq")
    q.add_argument("--out", required=True)
    q.add_argument("--seeds", type=int, nargs="*")
    q.add_argument("--jobs", nargs="*")
    a = ap.parse_args(argv)
    return {"slq": slq}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
