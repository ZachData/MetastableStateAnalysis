"""X19h″: the OV-sign edit at IOI's floor itself (1000, 2000), the flip and the half flip, against an N1 and a
size-matched N2 of 40 draws each (`design-X19h2.md`).

    METS_DATA=<main>/data python -m trackC_writeup.x19h2 run      # GPU; ≈ 20 min
    METS_DATA=<main>/data python -m trackC_writeup.x19h2 gate     # CPU
    METS_DATA=<main>/data python -m trackC_writeup.x19h2 read     # CPU

Tier 1, unregistered. X19h′'s passes (`x19hp`) and its floor set are reused unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from core.records import write_record
from trackB_circuit.b2a import REPO, seed_for
from trackC_writeup import c10_u1 as u1
from trackC_writeup import x19h
from trackC_writeup import x19hp as hp

OUT = u1.DATA / "trackC" / "x19h2" / "2026-12-20"
STEPS = (1000, 2000)
SETS = ("paper", "floor")
EDITS = ("t", "z")
N_DRAW = 40
Z_RE_TOL = 1e-6                     # placed (design gate 3): min Re λ after z ≥ −tol ‖T‖
X19HP_TOL = 1e-4                    # placed (design gate 4)
SELECT_SHA = "cb227513c4de"         # X19h′'s select.json (the floor set)


class X19h2Error(RuntimeError):
    pass


# ---------------------------------------------------------------- pure


def half_core(f: Dict[str, np.ndarray], Kp: np.ndarray) -> np.ndarray:
    """z: K + ½ (K′ − K). With K′ the eigen-flip, every Re λ < 0 goes to 0, Im λ and the rest kept."""
    return f["K"] + 0.5 * (Kp - f["K"])


def z_known(f: Dict[str, np.ndarray], a: Dict) -> Dict[str, float]:
    """Gate 3 for z on one head: min Re λ of Uᵀ K_z U over ‖T‖ (≥ −tol), and |Im λ| kept (over ‖K‖)."""
    U = a["Ub"]
    T = U.T @ f["K"] @ U
    ev, evz = np.linalg.eigvals(T), np.linalg.eigvals(U.T @ half_core(f, a["Kp"]) @ U)
    return {"min_re": float(evz.real.min() / np.linalg.norm(T)),
            "imag_err": float(np.max(np.abs(np.sort(np.abs(ev.imag)) - np.sort(np.abs(evz.imag))))
                              / max(np.linalg.norm(f["K"]), 1e-300))}


def cell_label(dt: float, n1: Sequence[float], n2: Sequence[float]) -> str:
    """Above all 80 null Δs "raises", below all "lowers", else "inside" (design "The rule")."""
    return hp.label(dt, list(n1) + list(n2))


def pair_reading(by_step: Dict[int, str]) -> str:
    """Over 1000 and 2000: the shared label if both read it, else "partial (<label> at <step>)" for the moving one(s)."""
    labs = [by_step[s] for s in STEPS]
    if len(set(labs)) == 1:
        return labs[0]
    moved = [f"{by_step[s]} at {s}" for s in STEPS if by_step[s] != "inside"]
    return "partial (" + "; ".join(moved) + ")"


def headline(readings: Dict[str, str], cells: Dict[str, str]) -> str:
    """"reaches IOI (<which>)" if a (set, edit) reads raises/lowers; "single cells" if only cells move; "not shown"."""
    hit = [f"{k} {v}" for k, v in sorted(readings.items()) if v in ("raises", "lowers")]
    if hit:
        return "reaches IOI (" + "; ".join(hit) + ")"
    if any(v != "inside" for v in cells.values()):
        return "single cells"
    return "not shown"


def alpha_for(target: float, draw_sum: float) -> float:
    if not draw_sum > 0:
        raise X19h2Error(f"a draw's flip has summed edit {draw_sum}")
    return target / draw_sum


# ---------------------------------------------------------------- the pass (GPU)


def z_cores(frames, arms, which, kind: str, step: int = 0, draw: int = 0):
    """Per-layer cores with z (or its N1 control) on ``which``, base elsewhere; and the summed relative edit."""
    from trackS_subspace.s2 import control_core, sizes
    from trackC_writeup.c10_u3_run import CTL_TOL
    out, tot = [], 0.0
    for l, row in enumerate(frames):
        cs = []
        for h, f in enumerate(row):
            if (l, h) not in which:
                cs.append(f["K"].copy())
                continue
            a = arms[(l, h)]
            Kz = half_core(f, a["Kp"])
            if kind == "z":
                M = Kz
            elif kind == "ctl":
                M = control_core(f, Kz, (a["Ub"], a["Ub"]), np.random.default_rng(seed_for("x19h2-ctl-z", step, draw, l, h)))
                want, got = sizes(f["K"], Kz), sizes(f["K"], M)
                if max(abs(want[0] - got[0]), abs(want[1] - got[1])) > CTL_TOL:
                    raise X19h2Error(f"z control {draw} at L{l}H{h}: {got} against {want} (known answer (iv))")
            else:
                raise X19h2Error(f"kind {kind}")
            tot += sizes(f["K"], M)[0]
            cs.append(M)
        out.append(np.stack(cs))
    return out, tot


def step_pass(step: int, sets: Dict[str, List[Tuple[int, int]]]) -> Dict:
    import gc
    import torch
    from trackS_subspace import s2
    from trackC_writeup import c10_u3_run as u3
    from trackC_writeup.x19hp_n2s import scaled_cores
    items = x19h.ioi_set()
    model, tok = s2.load(step)
    enc = hp.encode(tok, items)
    rec = {"step": step, "set_sha": x19h.set_sha(items), "known": {}, "configs": {}, "alphas": {}}
    un = hp.ld_pass(model, tok, items, enc)
    ref = np.asarray(json.loads((x19h.OUT / "ioi" / f"step{step}.json").read_text())["ld"])
    d = float(np.abs(un["ld"] - ref).max())
    rec["known"]["x19h"] = {"max_abs": d, "pass": bool(d <= hp.X19H_TOL)}
    heads = s2.Heads(model)
    arms = {(l, h): u3.arm_head(f) for l, h, f in heads.each()}
    draws = {nm: hp.rnd_draws(m, nm, N_DRAW) for nm, m in sets.items()}
    used = set().union(*sets.values(), *(set(x) for v in draws.values() for x in v))
    rec["known"]["arm"] = u3.arm_known_answers({k: arms[k] for k in used})
    fr = {(l, h): f for l, h, f in heads.each()}
    zk = [z_known(fr[k], arms[k]) for k in sorted(set().union(*sets.values()))]
    zw = {"min_re_min": min(x["min_re"] for x in zk), "imag_err_max": max(x["imag_err"] for x in zk)}
    zw["pass"] = bool(zw["min_re_min"] >= -Z_RE_TOL and zw["imag_err_max"] <= u3.IMAG_TOL)
    rec["known"]["z"] = zw
    hook = s2.Hook(model, heads)
    try:
        t_cores, _ = u3.cores_for(heads.frames, arms, None, "t")
        hook.set(t_cores)
        rec["known"]["readback"] = u3.hook_readback(hook, heads, arms, step)
        hook.set(heads.cores("base")[0])
        base = hp.ld_pass(model, tok, items, enc)
        dmax = float(np.abs(base["ld"] - un["ld"]).max())
        drel = float(abs(base["ld"].mean() - un["ld"].mean()) / abs(un["ld"].mean()))
        rec["known"]["wiring"] = {"max_abs": dmax, "mean_rel": drel,
                                  "pass": bool(dmax <= hp.WIRE_MAX and drel <= hp.WIRE_REL)}
        rec["unhooked"] = hp.summ(un, un["ld"], keep=True)
        rec["base"] = hp.summ(base, base["ld"], keep=True)

        def go(key, cores, size, keep=False):
            hook.set(cores)
            r = hp.ld_pass(model, tok, items, enc)
            rec["configs"][key] = {**hp.summ(r, base["ld"], keep), "edit_sum": size}

        for nm, m in sets.items():
            which = set(m)
            c, sz = u3.cores_for(heads.frames, arms, which, "t")
            go(f"{nm}/t", c, sz["edit_sum"], keep=True)
            c, zs = z_cores(heads.frames, arms, which, "z")
            go(f"{nm}/z", c, zs, keep=True)
            target = {"t": sz["edit_sum"], "z": zs}
            for i in range(N_DRAW):
                c, s1 = u3.cores_for(heads.frames, arms, which, "ctl", step, i)
                go(f"{nm}/t/n1_{i}", c, s1["edit_sum"])
                c, s1z = z_cores(heads.frames, arms, which, "ctl", step, i)
                go(f"{nm}/z/n1_{i}", c, s1z)
            for i, dr in enumerate(draws[nm]):
                full = u3.cores_for(heads.frames, arms, set(dr), "t")[1]["edit_sum"]
                for e in EDITS:
                    al = alpha_for(target[e], full)
                    c, s2z = scaled_cores(heads.frames, arms, set(dr), al)
                    go(f"{nm}/{e}/n2_{i}", c, s2z)
                    rec["alphas"][f"{nm}/{e}/{i}"] = al
            hook.set(heads.cores("base")[0])
    finally:
        hook.close()
    del model, heads, arms
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def run(out: Path) -> None:
    if hp.sha(hp.OUT / "select.json") != SELECT_SHA:
        raise X19h2Error("X19h′'s select.json is not the pinned one")
    sets = hp.set_members(hp.OUT)
    t0 = time.time()
    for step in STEPS:
        f = out / f"step{step}.json"
        if f.exists():
            if json.loads(f.read_text()).get("meas") != meas_sha():
                raise X19h2Error(f"{f}: another measurement; move it aside")
            continue
        rec = step_pass(step, sets)
        rec.update({"meas": meas_sha(), "code": code_sha(),
                    "sets": {k: [hp.name(*m) for m in v] for k, v in sets.items()}})
        write_record(f, rec, require=(("configs",),))
        c = rec["configs"]
        print(json.dumps({"step": step, "known": {k: v.get("pass") for k, v in rec["known"].items()},
                          "base_acc": rec["base"]["acc"], "s": round(time.time() - t0),
                          "first": {k: round(c[k]["delta"], 4) for k in ("paper/t", "paper/z")}}), flush=True)


# ---------------------------------------------------------------- gate and read (CPU)


def load_step(out: Path, step: int) -> Dict:
    r = json.loads((out / f"step{step}.json").read_text())
    if r.get("meas") != meas_sha() or r.get("step") != step:
        raise X19h2Error(f"step{step}.json is from another measurement or step")
    return r


def gate(out: Path) -> int:
    res = {"steps": {}, "meas": meas_sha(), "code": code_sha()}
    ok = True
    for s in STEPS:
        r = load_step(out, s)
        res["steps"][str(s)] = r["known"]
        ok = ok and all(bool(v.get("pass")) for v in r["known"].values())
    prev = json.loads((hp.OUT / "step2000.json").read_text())["configs"]
    cur = load_step(out, 2000)["configs"]
    rep = {nm: {"x19hp": prev[f"{nm}/t"]["delta"], "here": cur[f"{nm}/t"]["delta"]} for nm in SETS}
    rep_ok = all(abs(v["x19hp"] - v["here"]) <= X19HP_TOL for v in rep.values())
    res["x19hp_2000"] = {**rep, "pass": bool(rep_ok)}
    res["pass"] = bool(ok and rep_ok)
    write_record(out / "gate.json", res, require=(("steps",),))
    print(json.dumps(res))
    return 0 if res["pass"] else 1


def read(out: Path) -> Dict:
    g = json.loads((out / "gate.json").read_text())
    if not g.get("pass") or g.get("meas") != meas_sha():
        raise X19h2Error("the gate has not passed on this measurement")
    items = x19h.ioi_set()
    abba = np.array([it["order"] == "ABBA" for it in items])
    res = {"cells": {}, "readings": {}, "meas": meas_sha(), "code": code_sha(), "gate_sha": hp.sha(out / "gate.json"),
           "step_shas": {str(s): hp.sha(out / f"step{s}.json") for s in STEPS}}
    for s in STEPS:
        r = load_step(out, s)
        c = r["configs"]
        base = np.asarray(r["base"]["ld"])
        for nm in SETS:
            for e in EDITS:
                n1 = [c[f"{nm}/{e}/n1_{i}"]["delta"] for i in range(N_DRAW)]
                n2 = [c[f"{nm}/{e}/n2_{i}"]["delta"] for i in range(N_DRAW)]
                x = c[f"{nm}/{e}"]
                xl = np.asarray(x["ld"])
                al = [r["alphas"][f"{nm}/{e}/{i}"] for i in range(N_DRAW)]
                res["cells"][f"{s}/{nm}/{e}"] = {
                    "label": cell_label(x["delta"], n1, n2), "delta": x["delta"], "edit_sum": x["edit_sum"],
                    "acc": x["acc"], "acc_base": r["base"]["acc"], "logp_io": x["logp_io"],
                    "logp_io_base": r["base"]["logp_io"], "mean_ld_base": r["base"]["mean_ld"],
                    "n1": [min(n1), float(np.median(n1)), max(n1)], "n2": [min(n2), float(np.median(n2)), max(n2)],
                    "rank_n1": int(sum(v < x["delta"] for v in n1)), "rank_n2": int(sum(v < x["delta"] for v in n2)),
                    "alpha": [min(al), float(np.median(al)), max(al)], "alpha_above_1": int(sum(a > 1 for a in al)),
                    "delta_abba": float((xl - base)[abba].mean()), "delta_baba": float((xl - base)[~abba].mean())}
    for nm in SETS:
        for e in EDITS:
            res["readings"][f"{nm}/{e}"] = pair_reading({s: res["cells"][f"{s}/{nm}/{e}"]["label"] for s in STEPS})
    res["headline"] = headline(res["readings"], {k: v["label"] for k, v in res["cells"].items()})
    res["z_over_t"] = {f"{s}/{nm}": res["cells"][f"{s}/{nm}/z"]["delta"] / res["cells"][f"{s}/{nm}/t"]["delta"]
                       if res["cells"][f"{s}/{nm}/t"]["delta"] != 0 else None for s in STEPS for nm in SETS}
    write_record(out / "reading.json", res, require=(("cells",),))
    print(json.dumps({"headline": res["headline"], "readings": res["readings"],
                      "cells": {k: (v["label"], round(v["delta"], 3), [round(x, 3) for x in v["n1"]],
                                    [round(x, 3) for x in v["n2"]], v["rank_n1"], v["rank_n2"])
                                for k, v in res["cells"].items()}}, indent=1))
    return res


# ---------------------------------------------------------------- code identity


def meas_sha() -> str:
    from trackC_writeup import x19hp_n2s
    h = hashlib.sha256()
    for f in (half_core, z_known, z_cores, step_pass, alpha_for, x19hp_n2s.scaled_cores):
        h.update(inspect.getsource(f).encode())
    h.update(hp.meas_sha().encode())
    h.update(repr({"STEPS": STEPS, "N": N_DRAW, "SELECT": SELECT_SHA}).encode())
    return h.hexdigest()[:12]


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/x19h2.py").read_bytes()).hexdigest()[:12]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "gate", "read"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "run":
        run(out)
    elif a.cmd == "gate":
        return gate(out)
    else:
        read(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
