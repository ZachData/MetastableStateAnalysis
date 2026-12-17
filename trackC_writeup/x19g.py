"""X19g: when the four 7d members' specific share of copying vanishes (`design-X19.md` "X19g"; post hoc, beside U3).

    METS_DATA=<main>/data python -m trackC_writeup.x19g run     # GPU; U3's arm (b) and its 40 draws at 8000–54000
    METS_DATA=<main>/data python -m trackC_writeup.x19g read    # no GPU; with U3's 1000–4000 and X5b's 143000

Tier 1, unregistered, description.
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

OUT = u1.DATA / "trackC" / "x19" / "2026-12-16-g"
U3_OUT = u1.DATA / "trackC" / "c10" / "2026-12-15-u3"
X5B = u1.DATA / "trackC" / "c10" / "2026-12-15-x5b" / "x5b_143000.json"
E2_DIR = u1.OUT / "e2" / "pythia-410m"
NEW = (8000, 16000, 32000, 54000)
OLD = (1000, 2000, 4000)
ALL = OLD + NEW + (143000,)
R_M_BAR = 0.25            # placed (design "X19g"): half the init's E2 of about 0.5
W3_FRAC = 0.25            # placed: as X5b's W3


class X19gError(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for p in ("trackC_writeup/x19g.py", "trackC_writeup/c10_u3_run.py", "trackC_writeup/c10_u3.py", "trackS_subspace/s2.py"):
        h.update((REPO / p).read_bytes())
    return h.hexdigest()[:12]


def plan_b() -> List[Tuple[str, set, str, int]]:
    M = set(u3.members())
    p = [("t_M", M, "t", 0), ("g_M", M, "gain", 0)]
    p += [(f"rnd_{i}", set(row), "t", i) for i, row in enumerate(u3.rnd_draws())]
    return p


# ---------------------------------------------------------------- the pass (GPU)


def run(out: Path) -> None:
    import torch
    from trackS_subspace import s2
    out.mkdir(parents=True, exist_ok=True)
    s2._save(out / "plan.json", {**s2.run_meta(), "design": "trackC_writeup/design-X19.md 'X19g'", "code": code_sha(),
                                 "members": [f"L{l}H{h}" for l, h in u3.members()], "rnd_draws": u3.rnd_draws(), "steps": list(NEW)})
    t0 = time.time()
    for step in NEW:
        path = out / f"x19g_{step}.json"
        if path.exists() and json.loads(path.read_text()).get("done"):
            continue                                       # a finished step is kept whatever code wrote it (its code is in it)
        rec = s2._resume(path, {"code": code_sha(), "step": step, "configs": {}, "sizes": {}, "known": {}, "beside": {}})
        if rec.get("done") or rec.get("stopped"):
            continue
        model, tok = s2.load(step)
        heads = s2.Heads(model)
        inp = s2.Inputs(tok, "cuda")
        if "W3" not in rec["known"]:
            un = s2.run_config(model, inp)                     # unhooked, before any hook is installed
            rec["known"]["W3"] = {"unhooked": {"V": un["V"], "G": un["G"], "nll": float(np.mean(list(un["nll"].values())))}}
            s2._save(path, rec)
        if "wiring" not in rec["known"]:
            rec["known"]["wiring"] = u3.wiring_base(model, inp, heads)      # recorded, not gated (design)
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
                rec["beside"].setdefault("ind", {})["base"] = u3.member_ind(model, inp)
                for name, which, kind, draw in plan_b():
                    if ps.has(name) and name in rec["sizes"] and (name != "t_M" or "t_M" in rec["beside"]["ind"]):
                        continue
                    cores, szc = u3.cores_for(heads.frames, arms, which, kind, step, draw)
                    if not ps.has(name):
                        ps.run(name, cores)
                    rec["sizes"][name] = {"edit_sum": szc["edit_sum"], "n": len(szc["edit"])}
                    if name == "t_M":
                        hook.set(cores)
                        rec["beside"]["ind"]["t_M"] = u3.member_ind(model, inp)
                    s2._save(path, rec)
                rec["done"] = True
                s2._save(path, rec)
                print(f"step {step}: done, {len(rec['configs'])} configs ({time.time() - t0:.0f}s)", flush=True)
            finally:
                hook.close()
                ps = hook = None                           # the pass holds the base hidden states on the GPU (16000's OOM, 12-16)
        except u3.U3Refusal as e:
            rec["stopped"] = f"refused: {e}"
            s2._save(path, rec)
            print(f"step {step}: refused, {e}", flush=True)
        del model, heads, inp, arms
        gc.collect()
        torch.cuda.empty_cache()
    print(f"x19g run done ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------- the reading (no GPU)


def members_e2(step: int) -> List[float]:
    e2 = json.loads((E2_DIR / f"step{step}.json").read_text())["e2"]
    return [float(e2[l][h]) for l, h in u3.members()]


def median_e2(step: int) -> float:
    return float(np.median(json.loads((E2_DIR / f"step{step}.json").read_text())["e2"]))


UNRESOLVED = "unresolved"
#: outcomes that say nothing about whether the share vanished (CodeRabbit on #485): a refused step, a cell W3 cannot
#: resolve, an S2 cell not read
UNKNOWN = ("refused", "not resolvable", "not read")


#: outcomes that say the members' edit still lowers copying beyond its controls: "lost" is a larger reduction than
#: "weakened", not evidence that the share vanished (CodeRabbit on #486)
STILL = ("weakened", "lost")


def first_not_weakened(outcomes: Dict[int, str]):
    """The first step ≥ 2000 whose outcome is neither "weakened" nor "lost"; UNRESOLVED when a step that says nothing
    comes first, since the crossing could lie there."""
    for s in sorted(outcomes):
        if s < 2000 or outcomes[s] in STILL:
            continue
        return UNRESOLVED if outcomes[s] in UNKNOWN else s
    return None


def first_recovered(me2: Dict[int, float], bar: float = R_M_BAR) -> Optional[int]:
    for s in sorted(me2):
        if s > 1000 and me2[s] > bar:
            return s
    return None


def reading(v, r: Optional[int]) -> str:
    if v == UNRESOLVED:
        return "unresolved (a refused, unresolvable or unread step precedes the first one not weakened)"
    if v is None:
        return "not vanished by 143000"
    if r is None or v < r:
        return "fades before the members recover"
    return "with" if v == r else "after"


def _w3(rec: Dict) -> Dict:
    un, hb = rec["known"]["W3"]["unhooked"], rec["configs"]["base"]
    gap = abs(hb["G"] - un["G"])
    eff = abs(rec["configs"]["t_M"]["G"] - hb["G"])
    return {"gap_G": gap, "effect_b_G": eff, "gap_over_effect": gap / eff if eff > 0 else None,
            "b_resolvable": bool(eff > 0 and gap < W3_FRAC * eff)}


def read(out: Path) -> Dict:
    from core.records import write_record
    recs, shas, w3s, refused, codes = {}, {}, {}, {}, {}
    srcs = {s: U3_OUT / f"u3_{s}.json" for s in OLD} | {s: out / f"x19g_{s}.json" for s in NEW} | {143000: X5B}
    for s, p in srcs.items():
        if not p.exists():
            raise X19gError(f"{p} missing")
        body = p.read_bytes()
        r = json.loads(body)
        shas[str(s)] = hashlib.sha256(body).hexdigest()[:12]
        # U3's failed known answers carry no "stopped" (CodeRabbit on #485). On the new steps the design records the
        # wiring and does not gate it (W3 is the check), so (i) is left out of the refusal there.
        known = r.get("known", {}) if s in OLD else {k: x for k, x in r.get("known", {}).items() if k != "wiring"}
        why = r.get("stopped") or u3.refusal({**r, "known": known})
        if why:
            refused[s] = why
            continue
        if not r.get("done"):
            raise X19gError(f"{p} not done")
        recs[s] = r
        codes[str(s)] = r.get("code")
        if s in NEW or s == 143000:                # X5b's record carries W3 too (CodeRabbit on #485)
            w3s[str(s)] = _w3(r)
    rows, outcomes = {}, {}
    for s in ALL:
        if s in refused:
            rows[str(s)] = {"refused": refused[s]}
            outcomes[s] = "refused"
            continue
        row = u3.read_cells({s: recs[s]}, "t_M", "g_M", "rnd_", steps=(s,))[str(s)]
        g = row["G"]
        c = recs[s]["configs"]
        rnd = [c[f"rnd_{i}"]["G"] for i in range(u3.N_CTL)]
        out_ = g["outcome"] if g.get("read", True) else "not read"
        if str(s) in w3s and not w3s[str(s)]["b_resolvable"]:
            out_ = "not resolvable"
        outcomes[s] = out_
        rows[str(s)] = {"G": g["value"], "G_base": g["base"], "label": g["label"], "outcome": out_,
                        "excess": (g["value"] - float(np.median(rnd))) / g["base"],
                        "nll_rise": u3._nll(c["t_M"]) - u3._nll(c["base"]),
                        "ind": recs[s]["beside"].get("ind")}
    me2 = {s: float(np.median(members_e2(s))) for s in ALL}
    v, r = first_not_weakened(outcomes), first_recovered(me2)
    res = {"code": code_sha(), "records": shas, "record_codes": codes, "post_hoc": True, "rows": rows, "W3": w3s, "refused": {str(k): x for k, x in refused.items()},
           "members_e2_median": {str(s): me2[s] for s in ALL}, "members_e2": {str(s): members_e2(s) for s in ALL},
           "median_head_e2": {str(s): median_e2(s) for s in ALL},
           "wiring": {str(s): recs[s]["known"]["wiring"]["worst"] for s in NEW if s in recs},
           "v": v, "r_M": r, "reading": reading(v, r)}
    write_record(out / "readings.json", res, require=[("members_e2_median",)])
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
