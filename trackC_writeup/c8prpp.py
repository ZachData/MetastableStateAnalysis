"""
trackC_writeup/c8prpp.py — C8′ (r″): each arm's displacement applied at both onset states
(`design-C8prpp.md`). The rules are the pure functions here (tested in `tests/test_trackC_c8prpp.py`).

    python -m trackC_writeup.c8prpp measure --out <dir>   # GPU ≈ 2 min: q and ΔL, then the read
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Mapping, Optional, Sequence

from trackA_force.a1a import REPO

HDD = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p")
STATES = {"256": HDD / "n2/BK_3/ckpt/step256", "288": HDD / "n2/BK_3/ckpt/step288"}
DISP = {"d_E": (HDD / "p/BKd158_3/ckpt/step280", HDD / "n2/BK_3/ckpt/step280"),
        "d_L": (HDD / "pp/BKLd158_3/ckpt/step312", HDD / "n2/BK_3/ckpt/step312")}
R_READING = Path("trackC/c8p/2026-12-07-r/reading.json")      # under DATA: (r)'s λ_raw
LAM_KEYS = {"256": "256", "288": "BK_3@288"}
LAM_TOL = 1.02
HI, LO = 2.0, 0.5

CHECK_FAILED = "descriptive: a quotient exceeds the state's top eigenvalue"
S_EARLY = "the early state is sharper along both arms' displacements (≥ 2×)"
S_LATE = "the late state is sharper along both"
S_NEITHER = "the state's curvature along the arms' displacements is not ≥ 2× either way for both"
C_NEG = "a displacement lowers the loss at a state: not read"
C_EARLY = "the same displacement costs more loss at the early state (≥ 2×)"
C_LATE = "costs more at the late state"
C_NEITHER = "not ≥ 2× either way for both"


class C8prppRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8prpp.py").read_bytes()).hexdigest()[:12]


def check(q: Mapping[str, Mapping[str, float]], lam: Mapping[str, float]) -> bool:
    return all(abs(q[s][d]) <= lam[s] * LAM_TOL for s in q for d in q[s])


def r_state(ok: bool, q: Mapping[str, Mapping[str, float]]) -> dict:
    if not ok:
        return {"R_state": CHECK_FAILED}
    r = {d: q["256"][d] / q["288"][d] for d in q["256"]}
    lab = S_EARLY if all(v >= HI for v in r.values()) else S_LATE if all(0 < v <= LO for v in r.values()) \
        else S_NEITHER
    return {"r_q": r, "R_state": lab}


def r_cost(ok: bool, dl: Mapping[str, Mapping[str, float]]) -> dict:
    if not ok:
        return {"R_cost": CHECK_FAILED}
    if any(v <= 0 for s in dl for v in dl[s].values()):
        return {"R_cost": C_NEG}
    r = {d: dl["256"][d] / dl["288"][d] for d in dl["256"]}
    lab = C_EARLY if all(v >= HI for v in r.values()) else C_LATE if all(v <= LO for v in r.values()) \
        else C_NEITHER
    return {"r_L": r, "R_cost": lab}


def measure(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from core.records import write_record
    from trackA_force.a1a import DATA
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c8_sharp as cs
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lam_r = json.loads((DATA / R_READING).read_text())["lam"]
    lam = {s: float(lam_r[k]) for s, k in LAM_KEYS.items()}
    torch_, device = ct._torch()
    x, xh = cs.held_batch(device)
    disp = {}
    for name, (pa, pb) in DISP.items():
        wa, wb = load_file(str(pa / "model.safetensors")), load_file(str(pb / "model.safetensors"))
        disp[name] = {k: (wa[k].double() - wb[k].double()).float() for k in wa}
    norms = {n: float(sum(float((v.double() ** 2).sum()) for v in d.values())) ** 0.5 for n, d in disp.items()}

    def loss_of(m) -> float:
        with torch.no_grad():
            tot = 0.0
            for k in range(x.shape[0]):
                r = x[k:k + 1]
                lg = m(input_ids=r[:, :-1]).logits.float()
                tot += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), r[:, 1:].reshape(-1)))
            return tot / x.shape[0]
    q, dl, L0 = {}, {}, {}
    for s, path in STATES.items():
        m = cr.load_local(path, device)
        names = [n for n, _ in m.named_parameters()]
        for p in m.parameters():
            p.requires_grad_(True)
        op, params = cs.hvp_fn(m, x)
        L0[s] = loss_of(m)
        q[s], dl[s] = {}, {}
        for dn, d in disp.items():
            v = [d[n].to(device) for n in names]
            hv = op(v)
            q[s][dn] = float(sum((a_ * b_).sum() for a_, b_ in zip(v, hv))) / norms[dn] ** 2
            with torch.no_grad():
                for p, t in zip(params, v):
                    p.add_(t)
            dl[s][dn] = loss_of(m) - L0[s]
            with torch.no_grad():
                for p, t in zip(params, v):
                    p.sub_(t)
            print(json.dumps({"state": s, "d": dn, "q": q[s][dn], "dL": dl[s][dn]}), flush=True)
        del m, op, params
        torch.cuda.empty_cache()
    ok = check(q, lam)
    body = {"design": "trackC_writeup/design-C8prpp.md", "code": code_sha(), "batch_sha256": xh,
            "lam_raw_from_r": lam, "check": ok, "q": q, "dL": dl, "L0": L0, "norms": norms,
            **r_state(ok, q), **r_cost(ok, dl),
            "beside": {"q_dE_over_dL": {s: q[s]["d_E"] / q[s]["d_L"] for s in q},
                       "dL_dE_over_dL": {s: (dl[s]["d_E"] / dl[s]["d_L"]) if dl[s]["d_L"] else None for s in dl},
                       "observed_loss_ratio_p2": 0.85 / 0.12}}
    write_record(out / "reading.json", body, require=(("q",), ("dL",)))
    print(json.dumps({k: body.get(k) for k in ("check", "r_q", "R_state", "r_L", "R_cost")}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8prpp")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("measure").add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"measure": measure}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
