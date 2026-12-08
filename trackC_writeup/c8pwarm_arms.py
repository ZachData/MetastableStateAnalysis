"""
trackC_writeup/c8pwarm_arms.py — C8′ (warm″): each of the twelve restart arms against the shared
start state (step 256, (warm′)'s S256 counts) per item, at each read state, by the readers' own count
paths (`design-C8pwarm.md` "(warm″)"). Descriptive, no rule. CPU, on stored records.

    python -m trackC_writeup.c8pwarm_arms --out "$METS_DATA/trackC/c8p/2026-12-08-warm"
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pop as op
from trackC_writeup import c8pwarm as w
from trackC_writeup import c8pwarm_anchor as an

ORDERS = {"1": ("BKup", "BKD", "BKM", "BKX", "BKL"), "R": ("BKR", "BKM_R", "BKX_R", "BKL_R"),
          "3": ("BKup_3", "BKM_3", "BKL_3")}


class C8pwarmArmsRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pwarm_arms.py").read_bytes()).hexdigest()[:12]


def start_sha(ck_root: Path) -> str:
    f = ck_root / "ckpt" / "step256" / "model.safetensors"
    return hashlib.sha256(f.read_bytes()).hexdigest()[:16]


def minus_start(C: dict, start: np.ndarray, taus) -> dict:
    """Pure: per τ, per column, the sign-flip cell of C[τ][:, i] − start."""
    from trackC_writeup import c8po_rules as ro
    out = {}
    for k in taus:
        a = np.asarray(C[k], float)
        if a.shape[0] != len(start):
            raise C8pwarmArmsRefused(f"{a.shape[0]} items against a start of {len(start)}")
        out[k] = [ro.sign_cell(a[:, i] - start) for i in range(a.shape[1])]
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    from core import library
    from core.records import write_record
    from trackC_writeup import c8pn2 as n2
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    from trackC_writeup import c8po_rules as ro
    ap = argparse.ArgumentParser(prog="c8pwarm_arms")
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args(argv).out).resolve()
    anc_f = out / "anchor.json"
    anc = json.loads(anc_f.read_text())
    if anc.get("start_sha16") != an.SHA16:
        raise C8pwarmArmsRefused("anchor.json is not on the shared start")
    taus = list(w.TAUS)
    items = op._items()
    keys = [it.key for it in items]
    if keys != [it.key for it in library.load("val", rn.K, context="C8′ (warm″)")]:
        raise C8pwarmArmsRefused("the anchor's items are not the readers' items in order")
    start = {}
    for k in taus:   # the S256 counts, re-derived from the anchor's records (one array, all τ)
        from core.metrics import energy_violation_severity
        from trackC_writeup import c8pk_rules as pk
        c = np.zeros(len(items), int)
        for j, it in enumerate(items):
            f = op.rec_path(out, an.ARM, an.STEP, it.key)
            r = json.loads(f.read_text())
            an._check_rec(r, it.sha256, f)
            vio = np.zeros((1, len(r["e1c"]) - 1), int)
            for layer in energy_violation_severity(list(r["e1c"]), rel_tol=float(k))["violation_layers"]:
                vio[0, layer - 1] = 1
            c[j] = int(pk.outside_count(vio)[0])
        if abs(c.mean() - anc["anchor"][k]["S256_mean"]) > 0:
            raise C8pwarmArmsRefused(f"start at τ {k} re-derived {c.mean()} ≠ anchor {anc['anchor'][k]['S256_mean']}")
        start[k] = c
    pr = co.producers()
    C, steps, roots = {}, {}, {}
    for arm in ORDERS["1"] + ORDERS["R"]:
        root, code, ck, stored = pr["arms"][arm]
        C[arm] = co.counts(root, code, ck, arm, items, taus)
        if any(ro.s_six(C, arm, k).tolist() != list(stored[k]) for k in taus):
            raise C8pwarmArmsRefused(f"{arm}: six-state S re-derived differs from the stored S")
        steps[arm], roots[arm] = list(ro.steps(arm)), Path(ck)
    C3, _ = n2.counts3(w.DATA / "trackC/c8p/2026-12-06-n2", items, taus)
    for arm in ORDERS["3"]:
        C[arm], steps[arm], roots[arm] = C3[arm], list(n2.states(arm)), n2.arm_root(arm)
    res = {}
    for order, arms in ORDERS.items():
        for arm in arms:
            if start_sha(roots[arm]) != an.SHA16:
                raise C8pwarmArmsRefused(f"{arm} did not restart from the shared step-256 file")
            cells = {k: [] for k in taus}
            for k in taus:
                for cell in minus_start({k: C[arm][k]}, start[k].astype(float), [k])[k]:
                    cells[k].append(cell)
            res[arm] = {"order": order, "steps": steps[arm], "mean": {k: C[arm][k].mean(axis=0).tolist() for k in taus},
                        "minus_start": cells}
    body = {"design": "trackC_writeup/design-C8pwarm.md (warm″)", "code": code_sha(),
            "anchor": hashlib.sha256(anc_f.read_bytes()).hexdigest()[:12], "start_sha16": an.SHA16,
            "start_mean": {k: float(start[k].mean()) for k in taus}, "arms": res,
            "rerun": f"python -m trackC_writeup.c8pwarm_arms --out {out}"}
    write_record(out / "arms.json", body, require=(("arms",),))
    k = "9.61e-05"
    for arm, v in res.items():
        print(arm, v["order"], v["steps"], [f"{c['mean']:+.3f}({c['p']:.0e})" for c in v["minus_start"][k]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
