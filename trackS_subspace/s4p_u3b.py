"""S4′ U3b: Qc′'s gate with the positional plant sharpened (`design-S4p.md` "Amended 2026-12-18 06:35", Blocked 245 (b)).

    METS_REPO=$PWD METS_DATA=<main>/data HF_HOME=<HDD_1TB>/mets_data/hf python -m trackS_subspace.s4p_u3b gate --run <run> --out <dir>
    … python -m trackS_subspace.s4p_u3b read --out <dir>

Plant (i)'s score becomes τ · P / √e, τ fixed per planted head from the weights alone (P is input-free): the smallest
of 1, 2, 4, …, 4096 with median row top ≥ 0.8 over rows 16 … n − 1. Plant (ii)'s checks are U3's (`gate.json`, same
code). `s4p_u3.py` is imported unchanged (its records stay valid); the τ scaling enters by wrapping its `split` for
the planted head only. Post hoc twice (design). Tier 1.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from trackS_subspace import s4p_u3 as u3

TAU_GRID = tuple(2 ** k for k in range(13))       # 1 … 4096
TAU_TOP = 0.8                                     # placed (amendment): median row top the plant must reach
ROW_FROM = 16                                     # B7's


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- pure parts (tested)

def median_top(S: np.ndarray, row_from: int = ROW_FROM) -> float:
    """Median over rows i ≥ row_from of the largest causal softmax weight of score matrix S (n × n)."""
    n = S.shape[0]
    tops = []
    for i in range(row_from, n):
        r = S[i, :i + 1]
        e = np.exp(r - r.max())
        tops.append(float(e.max() / e.sum()))
    return float(np.median(tops)) if tops else float("nan")


def choose_tau(P: np.ndarray, e: int) -> Dict:
    """The amendment's τ rule on one head's positional score P (n × n, unscaled)."""
    prev = None
    for t in TAU_GRID:
        m = median_top(t * P / math.sqrt(e))
        if m >= TAU_TOP:
            return {"tau": t, "median_top": m, "median_top_half": prev, "condensable": True}
        prev = m
    return {"tau": None, "median_top": prev, "median_top_half": None, "condensable": False}


# ---------------------------------------------------------------- the sharpened plant

@contextlib.contextmanager
def sharpened(l: int, g: int, tau: float):
    """Inside: `u3.split` returns (τ P, C, X) for head (l, g) only, so the planted forward, K2 and the argmax all see
    τ P (the argmax is unchanged for τ > 0)."""
    orig = u3.split

    def split(w, ll, gg, h, p):
        P, C, X = orig(w, ll, gg, h, p)
        return (tau * P, C, X) if (ll, gg) == (l, g) else (P, C, X)

    u3.split = split
    try:
        yield
    finally:
        u3.split = orig


def cmd_gate(a) -> int:
    from core.records import write_record
    run, out = Path(a.run), Path(a.out) / Path(a.run).name
    old = json.loads((out / "gate.json").read_text())
    if old.get("code") != u3.code_sha():
        raise u3.U3Refused(f"{out / 'gate.json'} is not U3's (code {old.get('code')})")
    torch, device, cfg, lhash, items, ids, grid, L = u3._items(run)
    step = int(grid[-1])
    w = u3._weights(run, step, None, cfg["arm"], device)
    H = w["blocks.0.attn.W_Q"].shape[0]
    n = max(len(ids[p]) for p in items)
    pos = w["pos_embed.W_pos"][:n]
    checks: List[dict] = []
    taus = {}
    for l in u3.PLANT_LAYERS:
        e = w[f"blocks.{l}.attn.W_Q"].shape[-1]
        for g in range(H):
            P, _, _ = u3.split(w, l, g, pos, pos)          # P is input-free: h does not enter it
            t = choose_tau(P.double().cpu().numpy(), e)
            taus[f"L{l}H{g}"] = t
            if not t["condensable"]:
                checks.append({"layer": l, "head": g, "evaluable": False, "passed": False, "n_kept": 0,
                               "n_separable": 0, "tau": None, "why": "not condensable at τ ≤ 4096"})
                print(f"plant Pτ L{l}H{g}: not condensable", flush=True)
                continue
            with sharpened(l, g, float(t["tau"])):
                ps = u3._pass_all(w, ids, items, device, (l, g, "P"), k0=False)
                tb = u3.tables(ps, L, H)
            c = u3.plant_check("P", tb["head"][l, g])
            c.update(layer=l, head=g, tau=t["tau"], k2_max=max(p["chk"]["k2"] for p in ps),
                     sinks=u3._sink_summary(ps, items)["items_with_sinks"])
            checks.append(c)
            print(f"plant Pτ L{l}H{g}: τ {t['tau']} (top {t['median_top']:.2f}) kept {c['n_kept']} "
                  f"sep {c['n_separable']} sinks {c['sinks']} "
                  f"{'pass' if c['passed'] else ('FAIL' if c['evaluable'] else 'not evaluable')}", flush=True)
    v = u3.gate_verdict({"P": checks, "C": old["checks"]["C"]})
    rec = {"code": code_sha(), "u3_code": u3.code_sha(), "design": "trackS_subspace/design-S4p.md Amended 2026-12-18 06:35",
           "run": run.name, "step": step, "items": items, "library_hash": lhash, "taus": taus,
           "checks": {"P_tau": checks, "C_from_u3": old["checks"]["C"]}, "verdict": v,
           "rule": {"tau_grid": list(TAU_GRID), "tau_top": TAU_TOP, "row_from": ROW_FROM, "n": n}}
    write_record(out / "gate_tau.json", u3._clean(rec), require=["verdict"],
                 allow_constant={"verdict": "counts and flags; may repeat"})
    print(f"gate_tau {'PASSED' if v['passed'] else 'REFUSED'}: {json.dumps({k: v[k] for k in ('P', 'C')})}")
    return 0 if v["passed"] else 3


def cmd_read(a) -> int:
    """U3's read with the sharpened gate's verdict in place of U3's."""
    from core.records import write_record
    out = Path(a.out)
    res = {"code": code_sha(), "u3_code": u3.code_sha(), "design": "trackS_subspace/design-S4p.md Amended 2026-12-18 06:35",
           "post_hoc": "twice: after U3's gate refusal, and after its tables printed", "runs": {}}
    for name in u3.QC_RUNS:
        d = out / name
        st = json.loads((d / "steps.json").read_text())
        gate = json.loads((d / "gate_tau.json").read_text())
        if gate["code"] != code_sha():
            raise u3.U3Refused(f"{d}/gate_tau.json under {gate['code']}")
        r = {"gate_tau": gate["verdict"], "floors": {}}
        for fl in ("amended", "frozen_0.1"):
            steps = st[fl]["steps"]
            if not steps:
                r["floors"][fl] = {"rise": None, "reading": "not placed (no induction rise under this floor)"}
                continue
            rows = {}
            for s in steps:
                x = json.loads((d / "steps" / f"step{s}.json").read_text())
                if x["code"] != u3.code_sha():
                    raise u3.U3Refused(f"{d} step {s} under {x['code']}")
                rows[str(s)] = {c: {k: x["reading"][c][k] for k in ("reading", "f_P", "ci", "n_separable", "both_share")}
                                for c in u3.CLASSES}
            r["floors"][fl] = {"rise": st[fl]["rise"], "steps": steps,
                               "reading": rows if gate["verdict"]["passed"] else "refused by its sharpened gate"}
        res["runs"][name] = r
    res["n_runs"] = len(res["runs"])
    write_record(out / "read_tau.json", u3._clean(res), require=["n_runs"])
    for name, r in res["runs"].items():
        for fl, x in r["floors"].items():
            if isinstance(x["reading"], str):
                print(f"{name} [{fl}]: {x['reading']}")
                continue
            for s, row in x["reading"].items():
                print(f"{name} [{fl}] step {s}: " + "; ".join(f"{c} {row[c]['reading']}" for c in u3.CLASSES))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gate"); p.add_argument("--run", required=True); p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_gate)
    p = sub.add_parser("read"); p.add_argument("--out", required=True); p.set_defaults(fn=cmd_read)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
