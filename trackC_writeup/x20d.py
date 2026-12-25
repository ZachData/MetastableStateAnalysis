"""X20d: the two blocks, causally (`design-X20.md` "X20d", frozen 2026-12-17 before any output).

On pythia-410m seed 0 at steps 1000 and 4000, C10 U3's four 7d members edited together in S2's frame: arm ``in``
keeps the re-read block P_R K (every eigenvalue, the turn) and drops the transport block; arm ``out`` keeps the
transport block P_R⊥ K and drops every eigenvalue. Each is read on S2's G (copying) against 20 damage-matched random
edits (C10 U4's ``run_arm``). C10 U4's calibration gate runs first, under this code and its own seeds.

    METS_DATA=<main>/data python -m trackC_writeup.x20d gate    # GPU, step 1000; must pass before `run`
    METS_DATA=<main>/data python -m trackC_writeup.x20d run     # GPU; resumes per step and configuration
    METS_DATA=<main>/data python -m trackC_writeup.x20d read    # no GPU

Tier 1, unregistered, description.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from trackB_circuit.b2a import REPO
from trackC_writeup import c10_u1 as u1
from trackC_writeup import c10_u3_run as u3
from trackC_writeup import c10_u4 as u4
from trackC_writeup.c10_u3 import _e2

OUT = u1.DATA / "trackC" / "x20" / "2026-12-17-d"
STEPS = (1000, 4000)
GATE_STEP = 1000
EIG_TOL = 1e-9                      # placed: the arms' spectra against K's, relative to ||K||_F
ARMS = ("in", "out")


class X20dError(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for p in ("trackC_writeup/x20d.py", "trackC_writeup/c10_u4.py", "trackC_writeup/c10_u3_run.py",
              "trackC_writeup/c10_u3.py", "trackS_subspace/s2.py"):
        h.update((REPO / p).read_bytes())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- arms (CPU, pure; tested)

def split(f: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """K's re-read block P_R K and transport block P_R⊥ K in S2's frame (R = col(Cq), what the head reads)."""
    Ur, _ = np.linalg.qr(f["Cq"])
    K_in = Ur @ (Ur.T @ f["K"])
    return K_in, f["K"] - K_in


def _spec(f: Dict[str, np.ndarray], Bq: np.ndarray) -> np.ndarray:
    """The nonzero spectrum of Bq Cq^T as eig(Cq^T Bq) (k x k)."""
    return np.linalg.eigvals(f["Cq"].T @ Bq)


def _hausdorff(a: np.ndarray, b: np.ndarray) -> float:
    d = np.abs(a[:, None] - b[None, :])
    return float(max(d.min(1).max(), d.min(0).max()))


def arm_head(f: Dict[str, np.ndarray], kind: str) -> Dict:
    """One member's arm and its known answers, checked on the edit actually applied (Kp): Kp = X Cq^T (it still reads
    only R), its block on the dropped side is zero, and its spectrum eig(Cq^T X) is K's (``in``) or zero (``out``);
    omega and E2 beside."""
    if kind not in ARMS:
        raise X20dError(f"arm {kind}")
    K_in, K_out = split(f)
    Kp = K_in if kind == "in" else K_out
    Ur, _ = np.linalg.qr(f["Cq"])
    n = float(np.linalg.norm(f["K"]))
    Cq = f["Cq"]
    X = Kp @ Cq @ np.linalg.inv(Cq.T @ Cq)
    fac = float(np.linalg.norm(Kp - X @ Cq.T)) / n
    drop = float(np.linalg.norm(Kp - Ur @ (Ur.T @ Kp)) if kind == "in" else np.linalg.norm(Ur.T @ Kp)) / n
    lam, lam_p = _spec(f, f["Bq"]), np.linalg.eigvals(Cq.T @ X)
    spec = _hausdorff(lam_p, lam) / n if kind == "in" else float(np.abs(lam_p).max()) / n
    err = max(fac, drop, spec)
    return {"Kp": Kp, "eig_err": err, "pass": bool(err <= EIG_TOL),
            "omega": float(np.linalg.norm(K_in) ** 2 / n ** 2), "e2": _e2(lam),
            "edit": float(np.linalg.norm(Kp - f["K"]) / n)}


def arm(heads, kind: str) -> Tuple[Dict, Dict, Dict]:
    """The four members' edits, their spans (each head's whole frame, as U4's gate) and the known answers."""
    edits, spans, ka = {}, {}, {"pass": True, "heads": {}}
    for l, h in u3.members():
        f = heads.frames[l][h]
        a = arm_head(f, kind)
        ka["heads"][f"L{l}H{h}"] = {k: a[k] for k in ("eig_err", "pass", "omega", "e2", "edit")}
        ka["pass"] = ka["pass"] and a["pass"]
        edits[(l, h)] = a["Kp"]
        I = np.eye(f["K"].shape[0])
        spans[(l, h)] = (I, I)
    return edits, spans, ka


def reading_of(lab_in: str, lab_out: str) -> str:
    li, lo = lab_in == "lower", lab_out == "lower"
    if li and not lo:
        return "copying needs the transport block"
    if lo and not li:
        return "copying needs the re-read block"
    if li and lo:
        return "both"
    return "neither, beyond damage"


# ---------------------------------------------------------------- the pass (GPU)

def _open_step(step: int, path: Path):
    """C10 U4's `_open_step`, with this module's code hash in the record."""
    from trackS_subspace import s2
    rec = s2._resume(path, {"code": code_sha(), "step": step, "configs": {}, "sizes": {}, "known": {}, "beside": {},
                            "match": {}})
    if rec.get("code") != code_sha():
        raise X20dError(f"{path} was written by other code: {rec.get('code')}")
    model, tok = s2.load(step)
    heads = s2.Heads(model)
    inp = s2.Inputs(tok, "cuda")
    if "wiring" not in rec["known"]:
        rec["known"]["wiring"] = u3.wiring_base(model, inp, heads)
    s2._save(path, rec)
    u3._known(rec, "wiring", rec["known"]["wiring"], "(i)", f"worst {rec['known']['wiring'].get('worst')}")
    hook = s2.Hook(model, heads)
    ps = s2._Pass(path, rec, model, inp, hook, time.time())
    vb = rec["configs"]["base"]["V"]
    try:
        u3._known(rec, "base_v", {"V": vb, "panel": u3.PANEL_V[step], "pass": vb == u3.PANEL_V[step]}, "(ii)",
                  f"base V {vb}, panel {u3.PANEL_V[step]}")
    except u3.U3Refusal:
        s2._save(path, rec)
        hook.close()
        raise
    return rec, model, heads, inp, hook, ps


def _free() -> None:
    """After the caller has dropped its references (the model, the hook, the pass, the base cores): C10 U4's step 4000
    ran out of the 3080's memory when they were kept (12-15, LESSONS 3)."""
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def gate(out: Path) -> Dict:
    """C10 U4's gate under this code: the members zeroed read G "lower" against their 20 matched controls, and 5 matched
    null draws read "as its controls" in >= 4 (`u4.gate_read`)."""
    from trackS_subspace import s2
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"gate_{GATE_STEP}.json"
    rec, model, heads, inp, hook, ps = _open_step(GATE_STEP, path)
    try:
        base = heads.cores("base")[0]
        nll_base = u4._nll(rec["configs"]["base"])
        edits, spans = u4.members_zero(heads)
        u4.run_arm("z", edits, spans, GATE_STEP, ps, rec, model, inp, hook, heads, base, nll_base, "x20d-gate")
        u4.run_arm("z", edits, spans, GATE_STEP, ps, rec, model, inp, hook, heads, base, nll_base, "x20d-gate-null",
                   prefix="null", n=u4.N_NULL)
        rec["gate"] = g = u4.gate_read(rec)
        s2._save(path, rec)
    finally:
        hook.close()
    del model, heads, inp, hook, ps
    base = None
    _free()
    print(json.dumps(g), flush=True)
    return g


def run(out: Path) -> None:
    from trackS_subspace import s2
    gp = out / f"gate_{GATE_STEP}.json"
    g = u4.gate_read(json.loads(gp.read_text())) if gp.exists() else {}
    if not g.get("pass") or json.loads(gp.read_text()).get("code") != code_sha():
        raise X20dError(f"no passed gate from this code ({g}); X20d does not run")
    for step in STEPS:
        path = out / f"x20d_{step}.json"
        if path.exists():
            r = json.loads(path.read_text())
            if r.get("done") or u3.refusal(r) is not None:
                continue
        try:
            rec, model, heads, inp, hook, ps = _open_step(step, path)
        except u3.U3Refusal as e:
            print(f"step {step}: refused before any arm, {e}", flush=True)
            continue
        try:
            base = heads.cores("base")[0]
            nll_base = u4._nll(rec["configs"]["base"])
            for kind in ARMS:
                edits, spans, ka = arm(heads, kind)
                rec["known"].setdefault("arm_cells", {})[kind] = ka
                if not ka["pass"]:
                    rec["refused_cells"] = {**rec.get("refused_cells", {}), kind: "known answer (spectrum)"}
                    continue
                u4.run_arm(kind, edits, spans, step, ps, rec, model, inp, hook, heads, base, nll_base, f"x20d-{kind}")
                s2._save(path, rec)
            rec["done"] = True
            s2._save(path, rec)
            print(f"step {step}: done, {len(rec['configs'])} configs", flush=True)
        except u3.U3Refusal as e:
            s2._save(path, rec)
            print(f"step {step}: refused, {e}", flush=True)
        finally:
            hook.close()
        del model, heads, inp, hook, ps
        base = None
        _free()


# ---------------------------------------------------------------- the reading (no GPU)

def read(out: Path) -> Dict:
    from core.records import write_record
    gp = out / f"gate_{GATE_STEP}.json"
    gb = gp.read_bytes()
    g = u4.gate_read(json.loads(gb))
    if not g.get("pass") or json.loads(gb).get("code") != code_sha():
        raise X20dError(f"the gate does not pass under this code: {g}")
    res = {"code": code_sha(), "records": {gp.name: hashlib.sha256(gb).hexdigest()[:12]}, "gate": g, "steps": {}}
    for step in STEPS:
        p = out / f"x20d_{step}.json"
        body = p.read_bytes()
        res["records"][p.name] = hashlib.sha256(body).hexdigest()[:12]
        rec = json.loads(body)
        if rec.get("code") != code_sha():
            raise X20dError(f"{p} was written by other code")
        if u3.refusal(rec) is not None:
            res["steps"][str(step)] = {"refused": u3.refusal(rec)}
            continue
        if not rec.get("done"):
            raise X20dError(f"{p} not done")
        cells = {}
        for kind in ARMS:
            if kind in rec.get("refused_cells", {}):
                cells[kind] = {"refused": rec["refused_cells"][kind]}
            else:
                cells[kind] = u4.read_cell(rec, kind)
                cells[kind]["nll_rise"] = cells[kind]["target_rise"]
        labs = {k: (cells[k].get("G") or {}).get("raw") for k in ARMS}
        res["steps"][str(step)] = {
            "cells": cells, "base_G": rec["configs"]["base"]["G"],
            "members": rec["known"]["arm_cells"]["in"]["heads"] if "in" in rec["known"].get("arm_cells", {}) else None,
            "reading": reading_of(labs["in"], labs["out"]) if all(labs.values()) else "refused"}
    res["nll_rises"] = [c["nll_rise"] for s in res["steps"].values() for c in s.get("cells", {}).values()
                        if c.get("nll_rise") is not None]
    write_record(out / "readings.json", res, require=[("nll_rises",)] if res["nll_rises"] else [("gate", "effect_G")],
                 allow_constant={"nll_rises": "equal rises are a valid answer"})
    print(json.dumps({s: v.get("reading") for s, v in res["steps"].items()}), flush=True)
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="x20d")
    ap.add_argument("cmd", choices=("gate", "run", "read"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "gate":
        return 0 if gate(out).get("pass") else 2
    if a.cmd == "run":
        run(out)
        return 0
    read(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
