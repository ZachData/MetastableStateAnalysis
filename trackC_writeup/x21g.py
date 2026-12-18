"""X20g (thread X21): the turn's block and the token geometry (`design-X21.md` "X20g", **the user's freeze**, Blocked 246).

X20d's two arms on the four 7d members (``in``: keep the re-read block, drop the transport; ``out``: keep the transport,
drop every eigenvalue), each against 20 damage-matched random edits (C10 U4's ``run_arm``), read on S2's V (the energy
break's violations) and on C5's parting of identical tokens: P = the median, over v1's same-id pairs pooled across the 7
prompts, of 1 − cos between the two tokens at hidden state 24, the cloud centred over tokens (`c2_aniso.centred`, as
C5 M1u / X3g read it). Steps 512, 1000, 4000.

    METS_DATA=<main>/data python -m trackC_writeup.x21g gate    # GPU, step 1000: allowed before the freeze (calibration)
    METS_DATA=<main>/data python -m trackC_writeup.x21g run     # GPU; refuses until the design's X20g section is frozen
    METS_DATA=<main>/data python -m trackC_writeup.x21g read    # no GPU

Coded 2026-12-18 before the freeze and before any arm's output; X20d's records already hold V at 1000 and 4000 for
these arms (unread, `design-X21.md` "X20g"): this module re-runs them under its own code so that V and P come from one
pass, and it does not open X20d's records. Tier 1, unregistered, description.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from trackC_writeup import c10_u1 as u1
from trackC_writeup import c10_u3_run as u3
from trackC_writeup import c10_u4 as u4
from trackC_writeup import x20d

OUT = u1.DATA / "trackC" / "x21" / "2026-12-18-g"
STEPS = (512, 1000, 4000)
GATE_STEP = 1000
READ_STEP = 1000                     # the frozen reading's step (512 and 4000 beside)
STATE_T = 24                         # C5's read state (X3g's R_24)
NULL_AS_CTL_MIN = 4                  # placed (proposal): of the gate's 5 null draws, ≥ 4 read P "as its controls"
DESIGN = Path(__file__).resolve().parent / "design-X21.md"


class X21gError(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- pure parts (tested)

def parting_pairs(U: np.ndarray, ids: Sequence[int]) -> np.ndarray:
    """1 − cos over the prompt's same-id pairs (i < j, i ≥ 1; C5 M1u's set) in the token-centred cloud of U (n × d)."""
    from trackC_writeup.c2_aniso import centred
    from trackC_writeup.c5_m1u import same_pairs
    iu, ju, _ = same_pairs(np.asarray(ids))
    if len(iu) == 0:
        return np.zeros(0)
    V = U / np.linalg.norm(U, axis=1, keepdims=True)           # `layernorm_to_sphere`
    C = centred(V)
    return 1.0 - np.sum(C[iu] * C[ju], axis=1)


def parting(per_prompt: Dict[str, np.ndarray]) -> float:
    allp = np.concatenate([np.asarray(v, float) for v in per_prompt.values()])
    if allp.size == 0 or not np.all(np.isfinite(allp)):
        raise X21gError("parting: no finite same-id pairs")
    return float(np.median(allp))


def frozen(design_text: str) -> bool:
    """True once the design's X20g section carries a "**Frozen" line (written by the user's decision on 246)."""
    m = re.search(r"^## X20g.*?(?=^## |\Z)", design_text, re.S | re.M)
    return bool(m and re.search(r"^\*\*Frozen", m.group(0), re.M))


def moves(lab: Optional[str]) -> bool:
    return lab in ("lower", "higher")


def reading_of(lab_in: Optional[str], lab_out: Optional[str]) -> str:
    """The frozen rule (`design-X21.md` "X20g", 12-18 06:32): arm ``in`` drops the transport, ``out`` the re-read block."""
    mi, mo = moves(lab_in), moves(lab_out)
    if mo and not mi:
        return "the energy break needs the re-read block"
    if mi and not mo:
        return "the energy break needs the transport block"
    if mi and mo:
        return "both"
    return "neither, beyond damage"


def null_check(labels: List[str]) -> Dict:
    n_as = sum(1 for x in labels if x == "as its controls")
    return {"labels": labels, "as_its_controls": n_as, "pass": n_as >= NULL_AS_CTL_MIN}


# ---------------------------------------------------------------- S2's pass with P added

def _patch_s2() -> None:
    """S2's `_Pass` calls the module-global `run_config`; wrap it so every configuration also records P from the same
    forward pass (hidden states kept, P taken, then dropped unless the caller asked to keep them)."""
    from trackS_subspace import s2
    if getattr(s2.run_config, "_x21g", False):
        return
    orig = s2.run_config

    def run_config(model, inp, base_hs=None, keep_hs=False):
        r = orig(model, inp, base_hs=base_hs, keep_hs=True)
        hs = r.pop("_hs")
        per = {p: parting_pairs(hs[p][STATE_T].double().cpu().numpy(), inp.v1[p][0].tolist()) for p in inp.v1}
        r["P"] = parting(per)
        r["P_n_pairs"] = int(sum(len(v) for v in per.values()))
        if keep_hs:
            r["_hs"] = hs
        else:
            del hs
        return r

    run_config._x21g = True
    s2.run_config = run_config


def _open(step: int, path: Path):
    _patch_s2()
    x20d.code_sha = code_sha                    # the opener stamps and checks this module's hash, not X20d's
    return x20d._open_step(step, path)


def p_cell(rec: Dict, name: str, prefix: str = "ctl", n: Optional[int] = None) -> Dict:
    from trackS_subspace.s2 import cell
    c, m = rec["configs"], rec["match"][name]
    keep = [d for d in range(u4.N_CTL if n is None else n) if m[prefix][str(d)]["matched"]]
    if len(keep) < u4.MIN_MATCHED:
        return {"refused": f"{len(keep)} matched controls (< {u4.MIN_MATCHED})"}
    x = c[name]
    return {**cell(x["P"], [c[f"{name}_{prefix}_{d}"]["P"] for d in keep], d=x["D"],
                   d_ctl=[c[f"{name}_{prefix}_{d}"]["D"] for d in keep]), "base": c["base"]["P"]}


def gate(out: Path) -> Dict:
    """X20d's gate under this code (members zeroed: G "lower"; 5 null draws "as its controls" on G), plus P's null side:
    each null draw's P against the members-zero arm's 20 controls."""
    from trackS_subspace import s2
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"gate_{GATE_STEP}.json"
    rec, model, heads, inp, hook, ps = _open(GATE_STEP, path)
    try:
        base = heads.cores("base")[0]
        nll_base = u4._nll(rec["configs"]["base"])
        edits, spans = u4.members_zero(heads)
        u4.run_arm("z", edits, spans, GATE_STEP, ps, rec, model, inp, hook, heads, base, nll_base, "x20d-gate")
        u4.run_arm("z", edits, spans, GATE_STEP, ps, rec, model, inp, hook, heads, base, nll_base, "x20d-gate-null",
                   prefix="null", n=u4.N_NULL)
        g = u4.gate_read(rec)
        ctl = [rec["configs"][f"z_ctl_{d}"]["P"] for d in range(u4.N_CTL) if rec["match"]["z"]["ctl"][str(d)]["matched"]]
        from trackS_subspace.s2 import label
        labs = [label(rec["configs"][f"z_null_{d}"]["P"], np.asarray(ctl)) for d in range(u4.N_NULL)]
        g["P_null"] = null_check(labs)
        g["P_members_zero"] = p_cell(rec, "z")
        rec["gate"] = g
        s2._save(path, rec)
    finally:
        hook.close()
    del model, heads, inp, hook, ps
    base = None
    x20d._free()
    print(json.dumps({"G_gate": g.get("pass"), "P_null": g["P_null"], "P_members_zero": g["P_members_zero"].get("raw")},
                     default=str), flush=True)
    return g


def run(out: Path) -> None:
    from trackS_subspace import s2
    if not frozen(DESIGN.read_text(encoding="utf-8")):
        raise X21gError("design-X21.md's X20g section is not frozen (Blocked 246 is the user's); X20g does not run")
    gp = out / f"gate_{GATE_STEP}.json"
    if not gp.exists() or json.loads(gp.read_text()).get("code") != code_sha():
        raise X21gError("no gate from this code")
    g = json.loads(gp.read_text())["gate"]
    if not (u4.gate_read(json.loads(gp.read_text())).get("pass") and g["P_null"]["pass"]):
        raise X21gError(f"the gate does not pass ({g.get('P_null')}); X20g does not run")
    for step in STEPS:
        path = out / f"x21g_{step}.json"
        if path.exists() and json.loads(path.read_text()).get("done"):
            continue
        rec, model, heads, inp, hook, ps = _open(step, path)
        try:
            base = heads.cores("base")[0]
            nll_base = u4._nll(rec["configs"]["base"])
            for kind in x20d.ARMS:
                edits, spans, ka = x20d.arm(heads, kind)
                rec["known"].setdefault("arm_cells", {})[kind] = ka
                if not ka["pass"]:
                    rec["refused_cells"] = {**rec.get("refused_cells", {}), kind: "known answer (spectrum)"}
                    continue
                u4.run_arm(kind, edits, spans, step, ps, rec, model, inp, hook, heads, base, nll_base, f"x20d-{kind}")
                s2._save(path, rec)
            rec["done"] = True
            s2._save(path, rec)
            print(f"step {step}: done, {len(rec['configs'])} configs", flush=True)
        finally:
            hook.close()
        del model, heads, inp, hook, ps
        base = None
        x20d._free()


def read(out: Path) -> Dict:
    from core.records import write_record
    if not frozen(DESIGN.read_text(encoding="utf-8")):
        raise X21gError("not frozen")
    res = {"code": code_sha(), "steps": {}}
    for step in STEPS:
        rec = json.loads((out / f"x21g_{step}.json").read_text())
        if rec.get("code") != code_sha():
            raise X21gError(f"step {step} written by other code")
        cells = {}
        for kind in x20d.ARMS:
            if kind in rec.get("refused_cells", {}):
                cells[kind] = {"refused": rec["refused_cells"][kind]}
                continue
            cells[kind] = {**u4.read_cell(rec, kind), "P": p_cell(rec, kind)}
        res["steps"][str(step)] = {"cells": cells, "base_V": rec["configs"]["base"]["V"],
                                   "base_P": rec["configs"]["base"]["P"]}
    for v in res["steps"].values():
        for k in ("V", "P"):
            labs = {a: ((v["cells"].get(a) or {}).get(k) or {}).get("raw") for a in x20d.ARMS}
            v["reading_" + k] = reading_of(labs["in"], labs["out"]) if all(labs.values()) else "refused"
    res["reading"] = res["steps"][str(READ_STEP)]["reading_V"]
    res["n_steps"] = len(res["steps"])
    write_record(out / "readings.json", res, require=["n_steps"])
    print("READING (V, step 1000):", res["reading"])
    for s, v in res["steps"].items():
        print(s, json.dumps({k: {"V": (c.get("V") or {}).get("raw"), "P": (c.get("P") or {}).get("raw")}
                             for k, c in v["cells"].items()}))
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("gate", "run", "read"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    {"gate": gate, "run": run, "read": read}[a.cmd](Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
