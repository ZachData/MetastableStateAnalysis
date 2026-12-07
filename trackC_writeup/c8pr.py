"""
trackC_writeup/c8pr.py — C8′ (r): raw λ at the onset states and the overshoot's weight step
(`design-C8pr.md`, rules `c8pr_rules.py`).

    python -m trackC_writeup.c8pr measure --out <dir>   # GPU, ≈ 16 min: λ_raw on six states (lam.jsonl)
    python -m trackC_writeup.c8pr disp --out <dir>      # CPU: weight distances (disp.json)
    python -m trackC_writeup.c8pr read --out <dir>      # the rules on both (reading.json)

λ_raw by U2's instrument unchanged (`c8_sharp.held_batch`, ``hvp_fn``, ``power``); ``measure`` refuses
unless U2's gate passed under the current `c8_sharp_rules`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pr_rules as rr

HDD = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p")
U2_GATE = Path("trackC/c8/2026-11-27-u2/gate.json")            # under DATA
#: name → checkpoint directory, for λ_raw
LAM_STATES = {
    "256": HDD / "n2/BK_3/ckpt/step256",
    "BK_3@280": HDD / "n2/BK_3/ckpt/step280",
    "BK_3@288": HDD / "n2/BK_3/ckpt/step288",
    "BK_3@304": HDD / "n2/BK_3/ckpt/step304",
    "BKL_3@288": HDD / "n2/BKL_3/ckpt/step288",
    "B_K@288 (known)": Path("/run/media/system/HDD_1TB/mets_data/c4pdf/BK/ckpt/step288"),
}
ROOTS = {"BK_3": HDD / "n2/BK_3", "BK_3b": HDD / "pnull/BK_3", "BKup_3": HDD / "n2/BKup_3",
         "BKd158_3": HDD / "p/BKd158_3", "BKL_3": HDD / "n2/BKL_3", "BKLd158_3": HDD / "pp/BKLd158_3"}
DISP = (("BKup_3", 280), ("BKup_3", 288), ("BKd158_3", 280), ("BKd158_3", 288),
        ("BKL_3", 312), ("BKL_3", 320), ("BKLd158_3", 312), ("BKLd158_3", 320))
NULL_STEPS = (280, 288, 312, 320)


class C8prRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8pr.py", "trackC_writeup/c8pr_rules.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def measure(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackA_force.a1a import DATA
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c8_sharp as cs
    from trackC_writeup import c8_sharp_rules as sr
    g = json.loads((DATA / U2_GATE).read_text())
    if not g["pass"] or g["code"]["c8_sharp_rules"] != sr.code_sha():
        raise C8prRefused(f"U2's gate: pass {g['pass']}, rules {g['code']['c8_sharp_rules']} (now {sr.code_sha()})")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "lam.jsonl"
    done = {json.loads(x)["state"] for x in f.read_text().splitlines() if x.strip()} if f.exists() else set()
    torch, device = ct._torch()
    x, xh = cs.held_batch(device)
    with f.open("a") as fh:
        for name, d in LAM_STATES.items():
            if name in done:
                continue
            m = cr.load_local(d, device)
            for p in m.parameters():
                p.requires_grad_(True)
            op, params = cs.hvp_fn(m, x)
            t0 = time.time()
            r = cs.power(op, params)
            rec = {"state": name, "ckpt": str(d), "weights_sha256": _sha(d / "model.safetensors"),
                   "batch_sha256": xh, "code": {"c8pr": code_sha(), "c8_sharp": cs.code_sha(),
                                                "c8_sharp_rules": sr.code_sha()},
                   **r, "seconds": round(time.time() - t0, 1)}
            fh.write(json.dumps(rec) + "\n")  # json-writer: one λ per line, read back by read
            fh.flush()
            print(json.dumps({k: rec[k] for k in ("state", "mu", "iters", "converged", "seconds")}), flush=True)
            del m, op, params
            torch.cuda.empty_cache()
    return 0


def _weights(root: Path, s: int) -> dict:
    from safetensors.numpy import load_file
    return load_file(str(root / "ckpt" / f"step{s}" / "model.safetensors"))


def dist(a: dict, b: dict) -> float:
    if set(a) != set(b):
        raise C8prRefused("parameter names differ")
    return float(np.sqrt(sum(float(((a[k].astype(np.float64) - b[k].astype(np.float64)) ** 2).sum()) for k in a)))


def disp(a) -> int:
    from core import train_guard as tg
    from core.records import write_record
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    steps = sorted({s for _, s in DISP} | set(NULL_STEPS))
    for arm in ROOTS:
        for s in steps:
            if (arm in ("BK_3", "BK_3b")) or (arm, s) in DISP:
                tg.check_readable(ROOTS[arm], s)
    twin = {s: _weights(ROOTS["BK_3"], s) for s in steps}
    d = {f"{arm}@{s}": dist(_weights(ROOTS[arm], s), twin[s]) for arm, s in DISP}
    dn = {str(s): dist(_weights(ROOTS["BK_3b"], s), twin[s]) for s in NULL_STEPS}
    norm = {str(s): float(np.sqrt(sum(float((v.astype(np.float64) ** 2).sum()) for v in twin[s].values())))
            for s in steps}
    write_record(out / "disp.json", {"design": "trackC_writeup/design-C8pr.md", "code": code_sha(),
                                     "d": d, "d_null": dn, "twin_norm": norm},
                 require=(("d",), ("d_null",)))
    print(json.dumps({"d": d, "d_null": dn}))
    return 0


def read(a) -> int:
    from core.records import write_record
    out = Path(a.out)
    lam = {r["state"]: r for r in (json.loads(x) for x in (out / "lam.jsonl").read_text().splitlines() if x.strip())}
    if set(lam) != set(LAM_STATES):
        raise C8prRefused(f"λ for {sorted(lam)}, not {sorted(LAM_STATES)}")
    dj = json.loads((out / "disp.json").read_text())
    d = {(k.split("@")[0], int(k.split("@")[1])): v for k, v in dj["d"].items()}
    dn = {int(k): v for k, v in dj["d_null"].items()}
    mu = {k: float(r["mu"]) for k, r in lam.items()}
    conv = all(bool(r["converged"]) for r in lam.values())
    rc = rr.r_curv(mu["256"], mu["BK_3@288"], mu["B_K@288 (known)"], conv)
    rd = rr.r_disp(d, dn)
    # beside: κ at +32 and at 1.5054; the quadratic scale ½ λ d² at 1.58, +24
    kap = {"1.58 +32": d[("BKd158_3", 288)] / d[("BKLd158_3", 320)],
           "1.5054 +24": d[("BKup_3", 280)] / d[("BKL_3", 312)],
           "1.5054 +32": d[("BKup_3", 288)] / d[("BKL_3", 320)]}
    qe = 0.5 * mu["256"] * d[rr.EARLY_D] ** 2
    ql = 0.5 * mu["BK_3@288"] * d[rr.LATE_D] ** 2
    body = {"design": "trackC_writeup/design-C8pr.md", "rules": rr.code_sha(), "code": code_sha(),
            "lam": mu, "converged": conv, "known_ok": rr.known_ok(mu["B_K@288 (known)"]),
            "weights_sha256": {k: r["weights_sha256"] for k, r in lam.items()},
            "lam_jsonl_sha256": _sha(out / "lam.jsonl"), "disp_json_sha256": _sha(out / "disp.json"),
            **rc, **rd, "beside": {"kappa": kap, "d": dj["d"], "d_null": dj["d_null"],
                                   "quad_early": qe, "quad_late": ql, "quad_ratio": qe / ql,
                                   "observed_loss_ratio_p2": 0.85 / 0.12}}
    write_record(out / "reading.json", body, require=(("lam",), ("beside", "d")))
    print(json.dumps({k: body[k] for k in ("lam", "rho", "R_curv", "kappa", "R_disp")}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8pr")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("measure", "disp", "read"):
        sub.add_parser(name).add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"measure": measure, "disp": disp, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
