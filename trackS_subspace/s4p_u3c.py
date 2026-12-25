"""S4′ U3c: Qc′'s content picks split by source (`design-S4p.md` "U3c", frozen 2026-12-18 09:13, Blocked 249 (b)).

    METS_REPO=$PWD METS_DATA=<main>/data HF_HOME=<HDD_1TB>/mets_data/hf python -m trackS_subspace.s4p_u3c plants --run <run> --out <dir>
    … python -m trackS_subspace.s4p_u3c table --run <run> --out <dir>      (each Tu4 plain seed; U3's steps.json)
    … python -m trackS_subspace.s4p_u3c read --out <dir>

On the attention-only toy the next head's input is h = LN(x) with x = e + a (e the token's embedding row, a every
earlier layer's write). h = w⊙(e − ē)/σ + w⊙(a − ā)/σ + β, so the content score C = h_i M h_jᵀ + u·h_j splits into
C_emb (key side h_E) + C_wr (key side h_W) + a part constant along each row (K3). U3's kept pairs whose C picks k are
typed by whether C_emb's and C_wr's argmaxes pick k. `s4p_u3.py` is imported unchanged; its `forward` is swapped for
this module's (K0 ties it to `s4.toy_forward`, K4 to U3's recorded tables). Description, tier 1.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from trackS_subspace import s4
from trackS_subspace import s4p_u3 as u3

SRC_CELLS = ("emb_only", "wr_only", "both", "neither")
DISAGREE_MIN = 0.10                  # design: (emb_only + wr_only) ≥ 0.10 of content pairs per run and step
PLANT_COVER = 0.95                   # design: a planted part picks k on ≥ 0.95 of its kept pairs (code check)
PLANT_MIN = 50                       # design: a plant is evaluable on ≥ 50 kept pairs
K3_TOL = 1e-9                        # design: C − C_emb − C_wr's spread along j, relative to C's scale


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- pure parts (tested)

def _centre(t):
    return t - (t.mean(-1, keepdims=True) if isinstance(t, np.ndarray) else t.mean(-1, keepdim=True))


def stream_split(x, e, w_ln, b_ln, eps: float = 1e-5):
    """(h, h_E, h_W) of LN(x) with x = e + a: h = h_E + h_W + b_ln exactly (s4._ln's LN; numpy or torch)."""
    xc = _centre(x)
    sig = ((xc ** 2).mean(-1, keepdims=True) if isinstance(x, np.ndarray) else xc.pow(2).mean(-1, keepdim=True)) + eps
    sig = np.sqrt(sig) if isinstance(x, np.ndarray) else sig.sqrt()
    return xc / sig * w_ln + b_ln, _centre(e) / sig * w_ln, _centre(x - e) / sig * w_ln


def content_parts(h, hE, hW, M, u):
    """(C, C_emb, C_wr): C = h M hᵀ + u·h (U3's, row-constant parts dropped) and its key-side source parts."""
    C = h @ M @ h.T + (h @ u)[None, :]
    CE = h @ M @ hE.T + (hE @ u)[None, :]
    CW = h @ M @ hW.T + (hW @ u)[None, :]
    return C, CE, CW


def row_spread(R) -> float:
    """Largest spread along j of R's causal part (rows i, keys j ≤ i): 0 iff R is constant along each causal row."""
    R = np.asarray(R, dtype=float)
    n = R.shape[0]
    worst = 0.0
    for i in range(n):
        r = R[i, :i + 1]
        worst = max(worst, float(r.max() - r.min()))
    return worst


def src_cells(pE: np.ndarray, pW: np.ndarray) -> np.ndarray:
    """Counts (emb_only, wr_only, both, neither) of two bool arrays (U3's `table_cells`, renamed)."""
    return u3.table_cells(pE, pW)


def read_src(counts: np.ndarray) -> dict:
    """U3's per-class reading on (Q, 4) source counts, relabelled: its 'positional' is 'written' (f_W > 0.8),
    its 'content' is 'embedding' (f_W < 0.2). Counts must be ordered (wr_only, emb_only, both, neither) for U3."""
    r = u3.read_class(counts[:, [1, 0, 2, 3]])
    lab = {"positional": "written", "content": "embedding"}
    r["reading"] = lab.get(r["reading"], r["reading"])
    r["cells"] = dict(zip(SRC_CELLS, (int(x) for x in counts.sum(0))))
    r["f_W"] = r.pop("f_P")
    return r


def disagreement(counts: np.ndarray) -> Optional[float]:
    """(emb_only + wr_only) / all content pairs, from any array whose last axis is the four source cells."""
    t = np.asarray(counts).reshape(-1, 4).sum(0)
    return float((t[0] + t[1]) / t.sum()) if t.sum() else None


def plant_src_check(kind: str, cells: Sequence[int]) -> dict:
    """A planted head (scored by C_emb, kind 'E', or C_wr, 'W'): its own part picks k on ≥ PLANT_COVER of its kept
    pairs. ``cells`` are (emb_only, wr_only, both, neither) over all its kept pairs."""
    eo, wo, b, ne = (int(x) for x in cells)
    n = eo + wo + b + ne
    out = {"n_kept": n, "cells": dict(zip(SRC_CELLS, (eo, wo, b, ne)))}
    if n < PLANT_MIN:
        out.update(evaluable=False, passed=None)
        return out
    cover = ((eo if kind == "E" else wo) + b) / n
    out.update(evaluable=True, cover=cover, passed=bool(cover >= PLANT_COVER))
    return out


# ---------------------------------------------------------------- the forward (U3's, with the stream split)

def forward_src(w, ids, plant: Optional[Tuple[int, int, str]] = None, keep: Optional[dict] = None):
    """`s4p_u3.forward` (float64 Shortformer) that also stores each layer's (h, h_E, h_W) in ``keep``; ``plant`` =
    (layer, head, 'E' | 'W') replaces that head's score by C_emb (or C_wr) / √e."""
    import torch
    L = sum(1 for k in w if k.endswith(".attn.W_Q"))
    x = w["embed.W_E"][ids][None]
    e0 = x[0]
    n = x.shape[1]
    pos = w["pos_embed.W_pos"][:n][None]
    causal = torch.ones(n, n, dtype=torch.bool, device=x.device).tril()
    pats, hs, states = [], [], [x[0]]
    for l in range(L):
        p = f"blocks.{l}."
        h = s4._ln(x, w[p + "ln1.w"], w[p + "ln1.b"])
        qk = h + pos
        q = torch.einsum("bnd,hde->bhne", qk, w[p + "attn.W_Q"]) + w[p + "attn.b_Q"][None, :, None]
        k = torch.einsum("bnd,hde->bhne", qk, w[p + "attn.W_K"]) + w[p + "attn.b_K"][None, :, None]
        v = torch.einsum("bnd,hde->bhne", h, w[p + "attn.W_V"]) + w[p + "attn.b_V"][None, :, None]
        s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        hh, hE, hW = stream_split(x[0], e0, w[p + "ln1.w"], w[p + "ln1.b"])
        if keep is not None:
            keep[l] = (hh, hE, hW)
        if plant is not None and plant[0] == l:
            _, g, kind = plant
            M, u = _Mu(w, l, g)
            _, CE, CW = content_parts(hh, hE, hW, M, u)
            s = s.clone()
            s[0, g] = (CE if kind == "E" else CW) / math.sqrt(q.shape[-1])
        a = torch.softmax(torch.where(causal, s, torch.tensor(-torch.inf, device=x.device)), -1)
        x = x + torch.einsum("bhne,hed->bnd", a @ v, w[p + "attn.W_O"]) + w[p + "attn.b_O"]
        pats.append(a[0])
        hs.append(h[0])
        states.append(x[0])
    return torch.stack(pats), hs, states


def _Mu(w, l: int, g: int):
    pre = f"blocks.{l}.attn."
    WQ, WK, bQ = w[pre + "W_Q"][g], w[pre + "W_K"][g], w[pre + "b_Q"][g]
    return WQ @ WK.T, bQ @ WK.T


@contextlib.contextmanager
def swapped(plant=None, keep: Optional[dict] = None):
    """U3's `item_pass` with this module's forward (planted or not; ``keep`` receives the stream split)."""
    orig = u3.forward
    u3.forward = lambda w, ids, _p=None: forward_src(w, ids, plant, keep)
    try:
        yield
    finally:
        u3.forward = orig


def item_pass_src(w, ids: List[int], device, plant=None, k0: bool = False) -> dict:
    """U3's item pass plus, per layer ≥ 1 head, C_emb's and C_wr's argmax over U3's allowed keys, and K3."""
    import torch
    keep: dict = {}
    with swapped(plant, keep):
        it = u3.item_pass(w, ids, device, None, k0)
    n = it["n"]
    allowed = torch.as_tensor(u3.allowed_keys(n, it["sinks"]), device=device)
    L = len(keep)
    k3 = 0.0
    for l in range(1, L):
        hh, hE, hW = keep[l]
        for g in range(w[f"blocks.{l}.attn.W_Q"].shape[0]):
            M, u = _Mu(w, l, g)
            C, CE, CW = content_parts(hh, hE, hW, M, u)
            if plant is None:
                R = (C - CE - CW).cpu().numpy()
                k3 = max(k3, row_spread(R) / max(float(C.abs().max()), 1e-300))
            it["arg"][(l, g)]["E"] = torch.where(allowed, CE, -torch.inf).argmax(-1).cpu().numpy()
            it["arg"][(l, g)]["W"] = torch.where(allowed, CW, -torch.inf).argmax(-1).cpu().numpy()
    if plant is None and k3 > K3_TOL:
        raise u3.U3Refused(f"K3: C − C_emb − C_wr varies along a row by {k3:.3g} of C's scale")
    it["chk"]["k3"] = k3
    return it


def tables_src(items: List[dict], L: int, H: int) -> dict:
    """U3's kept pairs (`s4p_u3.tables`' loop, unchanged) → U3's (P, C) per-item cells (for K4) and, over the pairs
    whose C picks k, the source cells per item, layer pair and class; per planted-head source cells (all pairs)."""
    from trackB_circuit import b7_activity as b7
    stages = [it["stage"] for it in items]
    cnt = b7.pair_counts(stages, lags=())
    agree, joint = cnt["agree"].cpu().numpy(), cnt["joint"].cpu().numpy()
    Q = len(items)
    pc = np.zeros((Q, L - 1, 3, 4), dtype=np.int64)
    src = np.zeros((Q, L - 1, 3, 4), dtype=np.int64)
    head = np.zeros((L, H, 4), dtype=np.int64)
    for l in range(L - 1):
        ag, jt = agree[l, l + 1].sum(0), joint[l, l + 1].sum(0)
        hstar = ag.argmax(-1)
        enter = jt[np.arange(H), hstar] >= 50
        for q, it in enumerate(items):
            part = it["stage"]["part"].cpu().numpy()
            for h in np.nonzero(enter)[0]:
                g = int(hstar[h])
                a, b = part[l, h], part[l + 1, g]
                r = np.nonzero((a >= 0) & (a == b))[0]
                if r.size == 0:
                    continue
                i = r + u3._row_from()
                k = a[r]
                cls = u3.offset_class(i - k)
                ar = it["arg"][(l + 1, g)]
                pP, pC, pE, pW = ar["P"][i] == k, ar["C"][i] == k, ar["E"][i] == k, ar["W"][i] == k
                for c in range(3):
                    m = cls == c
                    pc[q, l, c] += u3.table_cells(pP[m], pC[m])
                    mc = m & pC
                    src[q, l, c] += src_cells(pE[mc], pW[mc])
                head[l + 1, g] += src_cells(pE, pW)
    return {"pc": pc, "src": src, "head": head}


def step_read_src(t: dict) -> dict:
    src = t["src"]
    d = disagreement(src)
    out = {"disagreement": d, "classes": {}}
    for c, name in enumerate(u3.CLASSES):
        r = read_src(src[:, :, c].sum(1))
        r["by_layer_pair"] = {f"{l}->{l + 1}": dict(zip(SRC_CELLS, (int(x) for x in src[:, l, c].sum(0))))
                              for l in range(src.shape[1])}
        if d is None or d < DISAGREE_MIN:
            r.update(reading="not separable by source", why=f"disagreement {d} < {DISAGREE_MIN}")
        out["classes"][name] = r
    return out


# ---------------------------------------------------------------- commands

def cmd_plants(a) -> int:
    from core.records import write_record
    run, out = Path(a.run), Path(a.out) / Path(a.run).name
    torch, device, cfg, lhash, items, ids, grid, L = u3._items(run)
    if a.items:
        items = items[:a.items]
    step = int(grid[-1])
    w = u3._weights(run, step, None, cfg["arm"], device)
    H = w["blocks.0.attn.W_Q"].shape[0]
    checks: Dict[str, List[dict]] = {"E": [], "W": []}
    for kind in ("E", "W"):
        for l in u3.PLANT_LAYERS:
            for g in range(H):
                ps = [item_pass_src(w, ids[p], device, (l, g, kind)) for p in items]
                tb = tables_src(ps, L, H)
                c = plant_src_check(kind, tb["head"][l, g])
                c.update(layer=l, head=g)
                checks[kind].append(c)
                print(f"plant {kind} L{l}H{g}: kept {c['n_kept']} "
                      f"{'pass' if c['passed'] else ('FAIL' if c['evaluable'] else 'not evaluable')}", flush=True)
    fails = [c for cs in checks.values() for c in cs if c["evaluable"] and not c["passed"]]
    v = {k: {"evaluable": sum(c["evaluable"] for c in cs), "passed": sum(bool(c["passed"]) for c in cs)}
         for k, cs in checks.items()}
    v["passed"] = not fails
    rec = {"code": code_sha(), "design": "design-S4p.md U3c (code check)", "run": run.name, "step": step,
           "items": items, "library_hash": lhash, "checks": checks, "verdict": v}
    write_record(out / ("plants_src.json" if not a.items else f"plants_src_items{a.items}.json"), u3._clean(rec),
                 require=["verdict"], allow_constant={"verdict": "counts and flags; may repeat"})
    print(f"plants {'PASSED' if v['passed'] else 'REFUSED (a bug)'}: {json.dumps(v)}")
    return 0 if v["passed"] else 3


def cmd_table(a) -> int:
    from core.records import write_record
    run, out = Path(a.run), Path(a.out) / Path(a.run).name
    torch, device, cfg, lhash, items, ids, grid, L = u3._items(run)
    st = json.loads((out / "steps.json").read_text())
    for s in st["amended"]["steps"]:
        f = out / "steps_src" / f"step{s}.json"
        if f.exists():
            continue
        u3rec = json.loads((out / "steps" / f"step{s}.json").read_text())
        if u3rec["items"] != items:
            raise u3.U3Refused(f"{run.name} step {s}: U3's items differ")
        w = u3._weights(run, s, None, cfg["arm"], device)
        H = w["blocks.0.attn.W_Q"].shape[0]
        ps = [item_pass_src(w, ids[p], device, None, k0=True) for p in items]
        tb = tables_src(ps, L, H)
        for c, name in enumerate(u3.CLASSES):                               # K4: U3's recorded table, exactly
            mine = tb["pc"][:, :, c].sum(1).tolist()
            if mine != u3rec["per_item"][name]:
                raise u3.U3Refused(f"K4: {run.name} step {s} class {name} differs from U3's record")
        rec = {"code": code_sha(), "run": run.name, "step": s, "items": items, "library_hash": lhash,
               "u3_code": u3rec["code"], "k4": "U3's per-item (P, C) table reproduced exactly",
               "k0_max": max(p["chk"]["k0"] for p in ps), "k1_max": max(p["chk"]["k1"] for p in ps),
               "k3_max": max(p["chk"]["k3"] for p in ps), "reading": step_read_src(tb),
               "per_item": {name: tb["src"][:, :, c].sum(1).tolist() for c, name in enumerate(u3.CLASSES)}}
        write_record(f, u3._clean(rec), require=["per_item"], allow_constant={"per_item": "an item may hold no pair"})
        r = rec["reading"]
        print(f"{run.name} step {s}: disagreement {r['disagreement']:.3f}; " + "; ".join(
            f"{c} {x['reading']} (sep {x['n_separable']}, f_W {x['f_W'] if x['f_W'] is None else round(x['f_W'], 3)})"
            for c, x in r["classes"].items()), flush=True)
    return 0


def cmd_read(a) -> int:
    from core.records import write_record
    out = Path(a.out)
    pl = json.loads((out / u3.QC_RUNS[0] / "plants_src.json").read_text())
    res = {"code": code_sha(), "design": "design-S4p.md U3c (frozen 2026-12-18 09:13)", "plants": pl["verdict"],
           "runs": {}}
    if pl["code"] != res["code"]:
        raise u3.U3Refused(f"the plants ran under {pl['code']}, this code is {res['code']}")
    for name in u3.QC_RUNS:
        d = out / name
        st = json.loads((d / "steps.json").read_text())
        rows = {}
        for s in st["amended"]["steps"]:
            x = json.loads((d / "steps_src" / f"step{s}.json").read_text())
            if x["code"] != res["code"]:
                raise u3.U3Refused(f"{d} step {s} under {x['code']}")
            rows[str(s)] = {"disagreement": x["reading"]["disagreement"],
                            **{c: {k: x["reading"]["classes"][c][k] for k in ("reading", "f_W", "ci", "n_separable",
                                                                              "both_share", "cells")}
                               for c in u3.CLASSES}}
        res["runs"][name] = {"role": "reading" if name == u3.QC_RUNS[0] else "beside", "steps": rows}
    res["n_runs"] = len(res["runs"])
    write_record(out / "read_src.json", u3._clean(res), require=["n_runs"])
    for name, r in res["runs"].items():
        for s, row in r["steps"].items():
            print(f"{name} step {s}: dis {row['disagreement']:.3f}; " + "; ".join(
                f"{c} {row[c]['reading']} (f_W {row[c]['f_W'] if row[c]['f_W'] is None else round(row[c]['f_W'], 3)})"
                for c in u3.CLASSES))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plants"); p.add_argument("--run", required=True); p.add_argument("--out", required=True)
    p.add_argument("--items", type=int, default=0, help="QUICK: the first N items only (written apart)")
    p.set_defaults(fn=cmd_plants)
    p = sub.add_parser("table"); p.add_argument("--run", required=True); p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_table)
    p = sub.add_parser("read"); p.add_argument("--out", required=True); p.set_defaults(fn=cmd_read)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
