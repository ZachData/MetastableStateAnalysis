"""X19g′: the four 7d members flipped one at a time at 4000–16000 (`design-X19p.md` "X19g′", frozen before any output).

    METS_DATA=<main>/data python -m trackC_writeup.x19p_g run     # GPU; per step base, t_m, g_m, every layer-mate
    METS_DATA=<main>/data python -m trackC_writeup.x19p_g read    # no GPU

Tier 1, unregistered, description; post hoc beside X19g.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from trackB_circuit.b2a import REPO
from trackC_writeup import c10_u1 as u1
from trackC_writeup import c10_u3_run as u3

OUT = u1.DATA / "trackC" / "x19p" / "2026-12-17-g"
X19G = u1.DATA / "trackC" / "x19" / "2026-12-16-g" / "readings.json"
E2_DIR = u1.OUT / "e2" / "pythia-410m"
STEPS = (4000, 8000, 16000)
READ_STEP = 8000
W3_FRAC = 0.25            # placed: as X5b's W3 and X19g
N_HEADS = 16


class X19pgError(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for p in ("trackC_writeup/x19p_g.py", "trackC_writeup/c10_u3_run.py", "trackC_writeup/c10_u3.py", "trackS_subspace/s2.py"):
        h.update((REPO / p).read_bytes())
    return h.hexdigest()[:12]


def meas_sha() -> str:
    """The measurement: U3's and S2's modules and this module's pass (CodeRabbit on #486). A completed step is reused,
    and read, only if it carries this; a reader-only edit changes `code_sha` and not this."""
    import inspect
    h = hashlib.sha256()
    for p in ("trackC_writeup/c10_u3_run.py", "trackC_writeup/c10_u3.py", "trackS_subspace/s2.py"):
        h.update((REPO / p).read_bytes())
    for f in (run, plan, layer_mates, catalogue, name):
        h.update(inspect.getsource(f).encode())
    h.update(repr({"N_HEADS": N_HEADS, "STEPS": STEPS}).encode())   # its configuration too (CodeRabbit on #486, round 2)
    return h.hexdigest()[:12]


def name(l: int, h: int) -> str:
    return f"L{l}H{h}"


def catalogue() -> set:
    from trackB_circuit.b2a import parse_head
    from trackS_subspace.s2 import G2_MEMBERS
    return {parse_head(m) for m in G2_MEMBERS}


def layer_mates(m: Tuple[int, int], cat: set, n_heads: int = N_HEADS) -> List[Tuple[int, int]]:
    """Every head of m's layer outside the 10 catalogue heads (the exhaustive single-head null)."""
    l = m[0]
    return [(l, h) for h in range(n_heads) if (l, h) not in cat]


def plan(members: Sequence[Tuple[int, int]], cat: set) -> List[Tuple[str, set, str]]:
    p = []
    for m in members:
        p += [(f"t_{name(*m)}", {m}, "t"), (f"g_{name(*m)}", {m}, "gain")]
    seen = set()
    for m in members:
        for c in layer_mates(m, cat):
            if c not in seen:
                seen.add(c)
                p.append((f"c_{name(*c)}", {c}, "t"))
    return p


# ---------------------------------------------------------------- the pass (GPU)


def run(out: Path) -> None:
    import torch
    from trackS_subspace import s2
    out.mkdir(parents=True, exist_ok=True)
    M, cat = u3.members(), catalogue()
    s2._save(out / "plan.json", {**s2.run_meta(), "design": "trackC_writeup/design-X19p.md 'X19g′'", "code": code_sha(),
                                 "members": [name(*m) for m in M], "configs": [n for n, _, _ in plan(M, cat)],
                                 "steps": list(STEPS)})
    t0 = time.time()
    for step in STEPS:
        path = out / f"x19pg_{step}.json"
        if path.exists():
            old = json.loads(path.read_text())
            if old.get("meas") != meas_sha():
                raise X19pgError(f"{path} was written by another measurement ({old.get('meas')}); move it aside")
            if old.get("done"):
                continue
        rec = s2._resume(path, {"code": code_sha(), "meas": meas_sha(), "step": step, "configs": {}, "sizes": {}, "known": {}})
        if rec.get("done") or rec.get("stopped"):
            continue
        model, tok = s2.load(step)
        heads = s2.Heads(model)
        inp = s2.Inputs(tok, "cuda")
        if "W3" not in rec["known"]:
            un = s2.run_config(model, inp)
            rec["known"]["W3"] = {"unhooked": {"V": un["V"], "G": un["G"], "nll": float(np.mean(list(un["nll"].values())))}}
            s2._save(path, rec)
        gc.collect()
        torch.cuda.empty_cache()
        arms = {(l, h): u3.arm_head(f) for l, h, f in heads.each()}
        try:
            u3._known(rec, "arm", u3.arm_known_answers(arms), "(iii)", "arm known answers")
            hook = s2.Hook(model, heads)
            try:
                ps = s2._Pass(path, rec, model, inp, hook, t0)
                t_cores, _ = u3.cores_for(heads.frames, arms, None, "t")
                hook.set(t_cores)
                rb = u3.hook_readback(hook, heads, arms, step)
                u3._known(rec, "readback", rb, "(v)", f"{rb['err_max']:.2e}")
                hook.set(heads.cores("base")[0])
                for nm, which, kind in plan(M, cat):
                    if ps.has(nm) and nm in rec["sizes"]:
                        continue
                    cores, szc = u3.cores_for(heads.frames, arms, which, kind, step, 0)
                    if not ps.has(nm):
                        ps.run(nm, cores)
                    rec["sizes"][nm] = {"edit_sum": szc["edit_sum"], "n": len(szc["edit"])}
                    s2._save(path, rec)
                rec["done"] = True
                s2._save(path, rec)
                print(f"step {step}: done, {len(rec['configs'])} configs ({time.time() - t0:.0f}s)", flush=True)
            finally:
                hook.close()
                ps = hook = None
        except u3.U3Refusal as e:
            rec["stopped"] = f"refused: {e}"
            s2._save(path, rec)
            print(f"step {step}: refused, {e}", flush=True)
        del model, heads, inp, arms
        gc.collect()
        torch.cuda.empty_cache()
    print(f"x19p_g run done ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------- the reading (no GPU)

WEAK = ("weakened", "lost")


def reading(outcomes: Dict[str, str], excess: Dict[str, float], joint: float) -> str:
    """At 8000: "one head's", "spread", "joint only", else "graded" (design "X19g′")."""
    hit = [m for m, o in outcomes.items() if o in WEAK]
    if len(hit) >= 2:
        return "spread"
    if not hit:
        return "joint only"
    return "one head's" if excess[hit[0]] <= 0.5 * joint else "graded"


def cell_outcome(outcome: str, read: bool, resolvable: bool) -> str:
    """W3 withholds a cell the wiring cannot resolve; S2 withholds one it reads "as its gain" (read False), whatever
    its outcome, "survives" included (CodeRabbit on #486: the first version kept S2's outcome and dropped its flag)."""
    if not resolvable:
        return "not resolvable"
    return outcome if read else "not read"


def member_cell(c: Dict, m: Tuple[int, int], cat: set) -> Dict:
    from trackS_subspace.s2 import cell, r2_read
    t, g = c[f"t_{name(*m)}"], c[f"g_{name(*m)}"]
    ctl = [c[f"c_{name(*x)}"] for x in layer_mates(m, cat)]
    cl = cell(t["G"], [x["G"] for x in ctl], gain=g["G"], d=t["D"], d_ctl=[x["D"] for x in ctl])
    rr = r2_read(cl, c["base"]["G"])
    return {**cl, **rr, "n_ctl": len(ctl),
            "excess": (t["G"] - float(np.median([x["G"] for x in ctl]))) / c["base"]["G"],
            "nll_rise": u3._nll(t) - u3._nll(c["base"])}


def read(out: Path) -> Dict:
    from core.records import write_record
    M, cat = u3.members(), catalogue()
    joint = json.loads(X19G.read_text())["rows"][str(READ_STEP)]["excess"]
    rows, shas = {}, {}
    for s in STEPS:
        p = out / f"x19pg_{s}.json"
        body = p.read_bytes()
        shas[str(s)] = hashlib.sha256(body).hexdigest()[:12]
        r = json.loads(body)
        if r.get("meas") != meas_sha():
            raise X19pgError(f"{p}: not from this measurement ({r.get('meas')} against {meas_sha()})")
        why = r.get("stopped") or u3.refusal({**r, "known": {k: x for k, x in r.get("known", {}).items() if k != "wiring"}})
        if why:
            rows[str(s)] = {"refused": why}
            continue
        if not r.get("done"):
            raise X19pgError(f"{p} not done")
        c = r["configs"]
        gap = abs(c["base"]["G"] - r["known"]["W3"]["unhooked"]["G"])
        e2 = json.loads((E2_DIR / f"step{s}.json").read_text())["e2"]
        row = {}
        for m in M:
            mc = member_cell(c, m, cat)
            eff = abs(c[f"t_{name(*m)}"]["G"] - c["base"]["G"])
            res = bool(eff > 0 and gap < W3_FRAC * eff)
            mc["W3"] = {"gap": gap, "effect": eff, "resolvable": res}
            mc["outcome_read"] = cell_outcome(mc["outcome"], mc.get("read", True), res)
            mc["e2"] = float(e2[m[0]][m[1]])
            mc["edit_sum"] = r["sizes"][f"t_{name(*m)}"]["edit_sum"]
            row[name(*m)] = mc
        row["sum_excess"] = float(sum(row[name(*m)]["excess"] for m in M))
        rows[str(s)] = row
    r8 = rows[str(READ_STEP)]
    if "refused" in r8:
        verdict = f"refused at {READ_STEP}: {r8['refused']}"
    else:
        outc = {name(*m): r8[name(*m)]["outcome_read"] for m in M}
        if any(o in ("not resolvable", "not read") for o in outc.values()):
            verdict = "unresolved (a member's cell is not resolvable or not read at 8000)"
        else:
            verdict = reading(outc, {k: r8[k]["excess"] for k in outc}, joint)
    res = {"code": code_sha(), "meas": meas_sha(), "records": shas, "post_hoc": True, "joint_excess_8000": joint, "rows": rows,
           "reading": verdict}
    write_record(out / "readings.json", res, require=[("rows",)])
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.out)
        return 0
    print(json.dumps(read(a.out), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
