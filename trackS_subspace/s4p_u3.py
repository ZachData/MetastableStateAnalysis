"""
trackS_subspace/s4p_u3.py — S4′ U3, Qc′: are the kept self / previous-token pairs content or position?
(`trackS_subspace/design-S4p.md` "Qc′" (frozen 2026-12-10, Blocked 224) and "Amended 2026-12-17"
(Blocked 234 (b), 244 (a)). Written 2026-12-18 before any U3 output.

**What it reads.** On Tu4 plain (seed 0 the reading, seeds 1–2 beside), at four steps fixed by the
run's own induction rise r_ind (the grid steps nearest r_ind/2, r_ind, 2 r_ind and the last), B7's
partners on the library's `val` k = 64 items (U2's item set: ¼ share and 1024 context beside), after
B7′'s second-sink rule. For each kept pair (query i, partner k of head h at layer l, the same k for
h's best-matched head g = h* at l + 1), the next head's **positional pattern** (P_ij = p_i M p_jᵀ +
b_Q W_Kᵀ p_jᵀ) and **content pattern** (C_ij = h_i M h_jᵀ + b_Q W_Kᵀ h_jᵀ) each either pick k (argmax
over the row's keys) or not: a 2 × 2 table (position only, content only, both, neither) per offset
class (self o = 0, prev o = 1, other). The reading per class and step: over the separable pairs
(position only + content only), the positional fraction f_P with a delete-one-item jackknife
interval; "positional" if the interval's lower edge > 0.8, "content" if its upper edge < 0.2,
"mixed" otherwise; **"not separable on this toy"** if fewer than 50 pairs are separable or "both"
holds more than ½ of the class's kept pairs (design "Qc′").

**Gate (before the read), two plants, at the run's last step.** One head's score at layer l + 1 is
replaced in the forward pass by P_ij only (positional plant) or C_ij only (content plant). Its kept
pairs must read position-only-or-both ≥ 0.95 and position-only ≥ 0.5 of separable (positional), and
the same with content (content plant). Both must pass. The fresh inits' table is beside, no bar.

**Choices the design left open, fixed here before any output:**
(1) Partners, rows and the drop are B7's and B7′'s, imported unchanged: `b7_activity.partners`
(TOP 0.5, W_MIN 0.05, ROW_FROM 16) on the stack after `b7p_sink.sink_rule` (SINK_FRAC 0.25,
SINK_MIN 50 condensed rows of a head in the item, SINK_LAYERS 2, 3 passes). The rule runs on every
item at every step read, the plants and the inits included; each item's dropped keys S_q are
recorded (the design's "sink check first").
(2) h* is B7's **entry** match (`b7_activity.matched`'s ``hstar_entry``: the head of l + 1 with the
most agreeing rows over all items, ties to the lowest index), and a head enters on ≥ MIN_JOINT (50)
jointly condensed rows with it. It is fixed in every jackknife draw (B7 fixes its entering set in
every draw). B7's leave-one-prompt-out h* is not used: Qc′ needs one g per pair.
(3) "P picks k" (and C, X): the argmax of the score row i over the keys a partner can be, j ∈ 1 … i
outside S_q (B7's partners never sit on key 0 or a dropped key), equals k. Scores are compared
before the 1/√d_head scale (argmax is scale-free). X_ij = h_i M p_jᵀ + p_i M h_jᵀ is reported
apart (its own pick column), never counted as content or position (design fence).
(4) Classes by o = i − k: self 0, prev 1, other ≥ 2. Pairs are pooled over the three layer pairs
(0→1, 1→2, 2→3) and over entering heads; each layer pair's table is reported beside.
(5) Jackknife: delete one item (the units that carry pairs; items with no pair stay in Q), the
interval f_P ± t_{0.975, Q − 1} · se_jk. A leave-one-out draw with no separable pair is NaN; a class
with any NaN draw reads "not separable on this toy" (it cannot have 50 separable pairs and lose all
of them with one item, unless one item holds them all; recorded).
(6) The gate plants **every head of layers 1–3** (24 heads × 2 kinds), not one: a superset, so
stricter. A planted head is **evaluable** when its kept pairs (as h* of an entering head at l = l1 − 1,
in the planted pass, all classes pooled) hold ≥ 50 separable pairs. The gate passes iff, for each
kind, at least one planted head is evaluable and every evaluable head passes its kind's two bars.
The planted score is P (or C) scaled by 1/√d_head, as its part of the real score is.
(7) Known answers, refusing otherwise, at every step read: K0, this module's float64 forward
reproduces `s4.toy_forward`'s patterns (≤ 1e-12); K1, softmax over the causal row of (C + X + P)/√e
equals the real pattern of every head of layers 1–3 (≤ 1e-9; math check fact 2,
`tools/math_checks/s4p_shortformer_split.py`); K2, a planted head's pattern equals softmax of its
planted score (≤ 1e-12).
(8) Steps: r_ind is the run's induction rise under **each** floor (244 (a)): the amended 2 × init
(the reading) and 0.1 (beside); both are `s4.rise_fall` on the run's recorded prefix series
(`u2_read/<run>/steps/*.json`), with "no rise" when the peak is below the floor. A floor under which
the run has no rise places no steps, and Qc′ under it reads "not placed (no induction rise)". The
four targets are snapped to the run's checkpoint grid (`s4.nearest`); duplicates are read once.
(9) B7's own cell read (`b7_activity.run_step`: P, N0, N1, descriptions) on the same dropped stacks
is recorded beside at each step, seed `seed_for("S4p", "U3", "b7", run, step)`; it enters no Qc′
reading.
(10) NUMERICS: weights and the forward in float64 on the GPU (TF32 off); argmax and counts on
integers; statistics float64.

    python -m trackS_subspace.s4p_u3 steps --runs <run dirs> --u2 <u2_read dir>
    python -m trackS_subspace.s4p_u3 gate  --run <run dir> --out <dir>
    python -m trackS_subspace.s4p_u3 table --run <run dir> --out <dir> --u2 <u2_read dir>
    python -m trackS_subspace.s4p_u3 inits --run <run dir> --out <dir>
    python -m trackS_subspace.s4p_u3 read  --out <dir>

Tier 1, description (nothing registered).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from trackS_subspace import s4

CLASSES = ("self", "prev", "other")
CELLS = ("pos_only", "con_only", "both", "neither")
MIN_SEP = 50                      # design: "fewer than 50 pairs are separable"
BOTH_MAX = 0.5                    # design: "both" holds more than ½
POS_HI, POS_LO = 0.8, 0.2         # design: positional above 0.8, content below 0.2
GATE_COVER, GATE_MAIN = 0.95, 0.5  # design: the plants' two bars
TARGETS = (0.5, 1.0, 2.0)         # design: r_ind/2, r_ind, 2 r_ind (and the last step)
FLOOR_OLD = 0.1                   # S4′'s frozen floor (beside, 244 (a))
FLOOR_FACTOR = 2.0                # 234 (b): 2 × the fresh inits' largest head
K0_TOL, K1_TOL, K2_TOL = 1e-12, 1e-9, 1e-12
PLANT_LAYERS = (1, 2, 3)
QC_RUNS = ("Tu4_plain_s0", "Tu4_plain_s1", "Tu4_plain_s2")   # design: seed 0, seeds 1–2 beside


class U3Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- pure parts (tested)

def qc_steps(r_ind: Optional[int], grid: Sequence[int]) -> List[int]:
    """The design's four steps for a rise r_ind, snapped to the grid, in order, without repeats."""
    if r_ind is None:
        return []
    out = [s4.nearest(int(round(f * r_ind)), grid) for f in TARGETS] + [int(grid[-1])]
    return sorted(set(out))


def rise_under(v: Sequence[float], grid: Sequence[int], floor: float) -> dict:
    """`s4.rise_fall` with "no rise" when the peak is below ``floor``."""
    r = s4.rise_fall(v, grid)
    if r["peak"] < floor:
        r.update(rise=None, no_rise=True, why=f"peak below {floor:.4g}")
    return r


def picks(S: np.ndarray, allowed: np.ndarray, rows: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Whether argmax_j S[i, j] over ``allowed[i]`` equals k, for each (i, k) in (rows, k)."""
    if rows.size == 0:
        return np.zeros(0, dtype=bool)
    sub = np.where(allowed[rows], S[rows], -np.inf)
    return sub.argmax(-1) == k


def allowed_keys(n: int, sinks: Sequence[int]) -> np.ndarray:
    """(n, n) bool: key j can be a partner of query i iff 1 ≤ j ≤ i and j ∉ S_q (choice 3)."""
    a = np.tril(np.ones((n, n), dtype=bool))
    a[:, 0] = False
    if len(sinks):
        a[:, list(sinks)] = False
    return a


def table_cells(p: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Counts (pos_only, con_only, both, neither) of two bool arrays."""
    return np.array([(p & ~c).sum(), (~p & c).sum(), (p & c).sum(), (~p & ~c).sum()], dtype=np.int64)


def offset_class(o: np.ndarray) -> np.ndarray:
    return np.where(o == 0, 0, np.where(o == 1, 1, 2))


def t975(df: int) -> float:
    from scipy.stats import t
    return float(t.ppf(0.975, df))


def jackknife_fp(counts: np.ndarray) -> dict:
    """``counts`` (Q, 4) per item: f_P = Σ pos / Σ (pos + con) and its delete-one-item interval."""
    pos, con = counts[:, 0].astype(float), counts[:, 1].astype(float)
    P, S = pos.sum(), (pos + con).sum()
    Q = counts.shape[0]
    f = P / S if S > 0 else float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        loo = (P - pos) / (S - (pos + con))
    if not np.isfinite(f) or not np.isfinite(loo).all() or Q < 3:
        return {"f_P": None if not np.isfinite(f) else float(f), "ci": None, "nan_draws": int((~np.isfinite(loo)).sum())}
    se = math.sqrt((Q - 1) / Q * float(((loo - loo.mean()) ** 2).sum()))
    h = t975(Q - 1) * se
    return {"f_P": float(f), "ci": [float(f - h), float(f + h)], "se": se, "nan_draws": 0}


def read_class(counts: np.ndarray) -> dict:
    """The design's reading for one class at one step from per-item counts (Q, 4)."""
    tot = counts.sum(0)
    n_all, n_sep = int(tot.sum()), int(tot[0] + tot[1])
    both_share = float(tot[2] / n_all) if n_all else None
    jk = jackknife_fp(counts)
    out = {"cells": dict(zip(CELLS, (int(x) for x in tot))), "n_kept": n_all, "n_separable": n_sep,
           "both_share": both_share, **jk}
    if n_sep < MIN_SEP:
        out.update(reading="not separable on this toy", why=f"{n_sep} separable pairs < {MIN_SEP}")
    elif both_share is not None and both_share > BOTH_MAX:
        out.update(reading="not separable on this toy", why=f"both {both_share:.3f} > {BOTH_MAX}")
    elif jk["ci"] is None:
        out.update(reading="not separable on this toy", why=f"{jk['nan_draws']} jackknife draws undefined")
    elif jk["ci"][0] > POS_HI:
        out.update(reading="positional", why=None)
    elif jk["ci"][1] < POS_LO:
        out.update(reading="content", why=None)
    else:
        out.update(reading="mixed", why=None)
    return out


def plant_check(kind: str, cells: Sequence[int]) -> dict:
    """A planted head's two bars on its kept pairs' table (all classes): kind 'P' or 'C'."""
    po, co, b, ne = (int(x) for x in cells)
    n, sep = po + co + b + ne, po + co
    main, other = (po, co) if kind == "P" else (co, po)
    out = {"n_kept": n, "n_separable": sep, "cells": dict(zip(CELLS, (po, co, b, ne)))}
    if sep < MIN_SEP:
        out.update(evaluable=False, passed=None)
        return out
    cover = (main + b) / n
    share = main / sep
    out.update(evaluable=True, cover=cover, main_share=share,
               passed=bool(cover >= GATE_COVER and share >= GATE_MAIN))
    return out


def gate_verdict(checks: Dict[str, List[dict]]) -> dict:
    """Choice 6: each kind needs ≥ 1 evaluable head, and every evaluable head passes."""
    out = {}
    for kind, cs in checks.items():
        ev = [c for c in cs if c["evaluable"]]
        out[kind] = {"evaluable": len(ev), "passed": sum(bool(c["passed"]) for c in ev),
                     "ok": bool(ev) and all(c["passed"] for c in ev)}
    out["passed"] = all(v["ok"] for v in out.values())
    return out


# ---------------------------------------------------------------- the forward and the split

def _w64(w):
    import torch
    return {k: v.to(torch.float64) for k, v in w.items()}


def forward(w, ids, plant: Optional[Tuple[int, int, str]] = None):
    """`s4.toy_forward` (Shortformer) for one sequence in float64, also returning each layer's LN'd
    input h_l; ``plant`` = (layer, head, 'P' | 'C') replaces that head's score by its P (or C) part,
    scaled by 1/√e. Returns (patterns (L, H, n, n), hs: list of (n, d), states)."""
    import torch
    L = sum(1 for k in w if k.endswith(".attn.W_Q"))
    x = w["embed.W_E"][ids][None]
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
        if plant is not None and plant[0] == l:
            _, g, kind = plant
            P, C, _ = split(w, l, g, h[0], pos[0])
            s = s.clone()
            s[0, g] = (P if kind == "P" else C) / math.sqrt(q.shape[-1])
        a = torch.softmax(torch.where(causal, s, torch.tensor(-torch.inf, device=x.device)), -1)
        x = x + torch.einsum("bhne,hed->bnd", a @ v, w[p + "attn.W_O"]) + w[p + "attn.b_O"]
        pats.append(a[0])
        hs.append(h[0])
        states.append(x[0])
    return torch.stack(pats), hs, states


def split(w, l: int, g: int, h, p):
    """(P, C, X) of head g at layer l (unscaled; row-constant parts dropped; math check fact 2)."""
    pre = f"blocks.{l}.attn."
    WQ, WK, bQ = w[pre + "W_Q"][g], w[pre + "W_K"][g], w[pre + "b_Q"][g]
    M = WQ @ WK.T
    u = bQ @ WK.T
    P = p @ M @ p.T + (p @ u)[None, :]
    C = h @ M @ h.T + (h @ u)[None, :]
    X = h @ M @ p.T + p @ M @ h.T
    return P, C, X


def _k1(w, hs, pos, pats, L: int) -> float:
    import torch
    worst = 0.0
    n = pos.shape[0]
    causal = torch.ones(n, n, dtype=torch.bool, device=pos.device).tril()
    for l in PLANT_LAYERS:
        if l >= L:
            continue
        e = w[f"blocks.{l}.attn.W_Q"].shape[-1]
        for g in range(w[f"blocks.{l}.attn.W_Q"].shape[0]):
            P, C, X = split(w, l, g, hs[l], pos)
            a = torch.softmax(torch.where(causal, (P + C + X) / math.sqrt(e), torch.tensor(-torch.inf, device=pos.device)), -1)
            worst = max(worst, float((a - pats[l, g]).abs().max()))
    return worst


# ---------------------------------------------------------------- one (weights, plant) pass over the items

def item_pass(w, ids: List[int], device, plant=None, k0: bool = False) -> dict:
    """One item: the dropped stack's partners, S_q, and each layer ≥ 1 head's P / C / X argmax per row."""
    import torch
    from trackB_circuit import b7_activity as b7
    from trackB_circuit import b7p_sink as bp
    x = torch.tensor(ids, device=device)
    with torch.no_grad():
        A, hs, _ = forward(w, x, plant)
        n = A.shape[-1]
        pos = w["pos_embed.W_pos"][:n]
        L, H = A.shape[:2]
        chk = {}
        if k0:
            _, ref, _ = s4.toy_forward(w, x[None], True)
            chk["k0"] = float(max((A[l] - ref[l][0]).abs().max() for l in range(L)))
            if chk["k0"] > K0_TOL:
                raise U3Refused(f"K0: the float64 forward differs from s4.toy_forward by {chk['k0']:.3g}")
            chk["k1"] = _k1(w, hs, pos, A, L)
            if chk["k1"] > K1_TOL:
                raise U3Refused(f"K1: softmax(C + X + P) differs from the pattern by {chk['k1']:.3g}")
        if plant is not None:
            l, g, kind = plant
            P, C, _ = split(w, l, g, hs[l], pos)
            S = (P if kind == "P" else C) / math.sqrt(w[f"blocks.{l}.attn.W_Q"].shape[-1])
            causal = torch.ones(n, n, dtype=torch.bool, device=device).tril()
            ref = torch.softmax(torch.where(causal, S, torch.tensor(-torch.inf, device=device)), -1)
            chk["k2"] = float((ref - A[l, g]).abs().max())
            if chk["k2"] > K2_TOL:
                raise U3Refused(f"K2: the planted head's pattern differs from its score's softmax by {chk['k2']:.3g}")
        st = bp.sink_stage(A)                                     # in place: the drop, then B7's stage 1
        sinks = st["rule"]["keys"]
        allowed = torch.as_tensor(allowed_keys(n, sinks), device=device)
        arg = {}
        for l in range(1, L):
            for g in range(H):
                P, C, X = split(w, l, g, hs[l], pos)
                arg[(l, g)] = {k: torch.where(allowed, S, -torch.inf).argmax(-1).cpu().numpy()
                               for k, S in (("P", P), ("C", C), ("X", X))}
    return {"stage": st, "sinks": sinks, "rule": st["rule"], "arg": arg, "n": n, "chk": chk}


def tables(items: List[dict], L: int, H: int) -> dict:
    """Kept pairs at entry h* (choice 2) → per-item counts (Q, LP, 3 classes, 4 cells) and the X
    column, per (l + 1, g) head counts (all classes) for the plants."""
    from trackB_circuit import b7_activity as b7
    stages = [it["stage"] for it in items]
    cnt = b7.pair_counts(stages, lags=())
    agree, joint = cnt["agree"].cpu().numpy(), cnt["joint"].cpu().numpy()      # (L, L, Q, H, H)
    Q = len(items)
    per = np.zeros((Q, L - 1, 3, 4), dtype=np.int64)
    xcol = np.zeros((Q, L - 1, 3, 2), dtype=np.int64)                         # X picks k: yes, no
    head = np.zeros((L, H, 4), dtype=np.int64)
    match = []
    for l in range(L - 1):
        ag, jt = agree[l, l + 1].sum(0), joint[l, l + 1].sum(0)                # (H, G)
        hstar = ag.argmax(-1)                                                  # ties: lowest g
        je = jt[np.arange(H), hstar]
        enter = je >= 50
        match.append({"l": l, "hstar": hstar.tolist(), "joint_entry": je.tolist(), "enter": enter.tolist()})
        for q, it in enumerate(items):
            part = it["stage"]["part"].cpu().numpy()                           # (L, H, R)
            for h in np.nonzero(enter)[0]:
                g = int(hstar[h])
                a, b = part[l, h], part[l + 1, g]
                r = np.nonzero((a >= 0) & (a == b))[0]
                if r.size == 0:
                    continue
                i = r + _row_from()
                k = a[r]
                cls = offset_class(i - k)
                ar = it["arg"][(l + 1, g)]
                pP, pC, pX = ar["P"][i] == k, ar["C"][i] == k, ar["X"][i] == k
                for c in range(3):
                    m = cls == c
                    per[q, l, c] += table_cells(pP[m], pC[m])
                    xcol[q, l, c] += [int(pX[m].sum()), int((~pX[m]).sum())]
                head[l + 1, g] += table_cells(pP, pC)
    return {"per": per, "xcol": xcol, "head": head, "match": match}


def _row_from() -> int:
    from trackB_circuit import b7_activity as b7
    return b7.ROW_FROM


def step_read(t: dict) -> dict:
    """Per class (pooled over layer pairs) the reading; each layer pair's cells beside; X beside."""
    per = t["per"]
    out = {}
    for c, name in enumerate(CLASSES):
        r = read_class(per[:, :, c].sum(1))
        r["by_layer_pair"] = {f"{l}->{l + 1}": dict(zip(CELLS, (int(x) for x in per[:, l, c].sum(0))))
                              for l in range(per.shape[1])}
        xs = t["xcol"][:, :, c].sum((0, 1))
        r["x_picks"] = {"yes": int(xs[0]), "no": int(xs[1])}
        out[name] = r
    return out


# ---------------------------------------------------------------- inputs

def _items(run: Path):
    from trackS_subspace import s4p_u2 as u2
    torch, device, cfg, texts, lhash, items, ids, grid, L = u2._setup(run)
    return torch, device, cfg, lhash, items, ids, grid, L


def _weights(run: Path, step: Optional[int], init_seed: Optional[int], arm: str, device):
    from trackS_subspace import s4p_u2 as u2
    return _w64(u2._weights(run, step, init_seed, arm, device))


def _pass_all(w, ids: Dict[str, List[int]], items: List[str], device, plant=None, k0=False) -> List[dict]:
    return [item_pass(w, ids[p], device, plant, k0) for p in items]


def _sink_summary(passes: List[dict], items: List[str]) -> dict:
    keys = {p: x["sinks"] for p, x in zip(items, passes)}
    return {"items_with_sinks": sum(bool(v) for v in keys.values()), "keys": {p: v for p, v in keys.items() if v},
            "floored": {p: x["rule"]["floored"] for p, x in zip(items, passes) if x["rule"]["floored"]},
            "unconverged": {p: x["rule"]["unconverged"] for p, x in zip(items, passes) if x["rule"]["unconverged"]}}


def run_steps(run: Path, u2_dir: Path) -> dict:
    """Choice 8: r_ind under both floors from the run's recorded prefix series, and the steps."""
    from trackS_subspace import s4p_train as t
    cfg = json.loads((run / "config.json").read_text())
    grid = t.ckpt_grid(int(cfg["steps"]))
    d = u2_dir / run.name
    null = json.loads((d / "null.json").read_text())
    v = [json.loads((d / "steps" / f"step{s}.json").read_text())["probe"]["prefix_max"] for s in grid]
    new_floor = FLOOR_FACTOR * float(null["init_head_max"]["prefix"])
    out = {"run": run.name, "init_head_max": null["init_head_max"]["prefix"]}
    for name, fl in (("amended", new_floor), ("frozen_0.1", FLOOR_OLD)):
        r = rise_under(v, grid, fl)
        out[name] = {"floor": fl, "rise": r["rise"], "peak": r["peak"], "peak_step": r["peak_step"],
                     "steps": qc_steps(r["rise"], grid)}
    return out


# ---------------------------------------------------------------- commands

def cmd_steps(a) -> int:
    for r in a.runs:
        x = run_steps(Path(r), Path(a.u2))
        print(json.dumps(x))
    return 0


def _clean(x):
    from trackB_circuit import b7_activity as b7
    return b7.clean(x)


def cmd_gate(a) -> int:
    from core.records import write_record
    run, out = Path(a.run), Path(a.out) / Path(a.run).name
    torch, device, cfg, lhash, items, ids, grid, L = _items(run)
    if a.items:
        items = items[:a.items]
    step = int(grid[-1])
    w = _weights(run, step, None, cfg["arm"], device)
    H = w["blocks.0.attn.W_Q"].shape[0]
    checks: Dict[str, List[dict]] = {"P": [], "C": []}
    for kind in ("P", "C"):
        for l in PLANT_LAYERS:
            for g in range(H):
                ps = _pass_all(w, ids, items, device, (l, g, kind), k0=False)
                tb = tables(ps, L, H)
                c = plant_check(kind, tb["head"][l, g])
                c.update(layer=l, head=g, k2_max=max(p["chk"]["k2"] for p in ps),
                         sinks=_sink_summary(ps, items)["items_with_sinks"])
                checks[kind].append(c)
                print(f"plant {kind} L{l}H{g}: kept {c['n_kept']} sep {c['n_separable']} "
                      f"{'pass' if c['passed'] else ('FAIL' if c['evaluable'] else 'not evaluable')}", flush=True)
    v = gate_verdict(checks)
    rec = {"code": code_sha(), "design": "trackS_subspace/design-S4p.md Qc′ gate", "run": run.name, "step": step,
           "items": items, "library_hash": lhash, "checks": checks, "verdict": v,
           "rule": {"min_sep": MIN_SEP, "cover": GATE_COVER, "main": GATE_MAIN, "layers": list(PLANT_LAYERS)}}
    write_record(out / ("gate.json" if not a.items else f"gate_items{a.items}.json"), _clean(rec),
                 require=["verdict"], allow_constant={"verdict": "counts and flags; may repeat"})
    print(f"gate {'PASSED' if v['passed'] else 'REFUSED'}: {json.dumps({k: v[k] for k in ('P', 'C')})}")
    return 0 if v["passed"] else 3


def _one_step(w, ids, items, device, L, run_name: str, step, b7_beside: bool = True) -> dict:
    from trackB_circuit import b7_activity as b7
    from trackB_circuit.b2a import seed_for
    ps = _pass_all(w, ids, items, device, None, k0=True)
    H = w["blocks.0.attn.W_Q"].shape[0]
    tb = tables(ps, L, H)
    rec = {"step": step, "reading": step_read(tb), "match": tb["match"],
           "per_item": {name: tb["per"][:, :, c].sum(1).tolist() for c, name in enumerate(CLASSES)},
           "sink": _sink_summary(ps, items),
           "k0_max": max(p["chk"]["k0"] for p in ps), "k1_max": max(p["chk"]["k1"] for p in ps)}
    if b7_beside:
        try:
            res = b7.run_step([p["stage"] for p in ps], seed_for("S4p", "U3", "b7", run_name, step))
            rec["b7_beside"] = [{k: c.get(k) for k in ("l", "description", "not_read_because", "P", "N0", "N1",
                                                       "P_minus_N0_ci", "P_minus_N1_ci", "n_enter", "joint_rows")}
                                for c in res["cells"]]
        except Exception as e:                                   # beside only: recorded, never a reading
            rec["b7_beside"] = {"error": f"{type(e).__name__}: {e}"}
    return rec


def cmd_table(a) -> int:
    from core.records import write_record
    run, out = Path(a.run), Path(a.out) / Path(a.run).name
    g = out / "gate.json"
    if not g.exists():
        raise U3Refused(f"{g} missing: the gate runs first")
    gate = json.loads(g.read_text())
    if gate["code"] != code_sha():
        raise U3Refused(f"the gate ran under {gate['code']}, this code is {code_sha()}")
    torch, device, cfg, lhash, items, ids, grid, L = _items(run)
    if gate["items"] != items:
        raise U3Refused("the gate's items differ")
    st = run_steps(run, Path(a.u2))
    steps = sorted(set(st["amended"]["steps"]) | set(st["frozen_0.1"]["steps"]))
    for s in steps:
        f = out / "steps" / f"step{s}.json"
        if f.exists():
            continue
        w = _weights(run, s, None, cfg["arm"], device)
        rec = _one_step(w, ids, items, device, L, run.name, s)
        rec.update(code=code_sha(), run=run.name, items=items, library_hash=lhash, gate_passed=gate["verdict"]["passed"])
        write_record(f, _clean(rec), require=["per_item"], allow_constant={"per_item": "an item may hold no pair of a class"})
        print(f"{run.name} step {s}: " + "; ".join(
            f"{c} {r['reading']} (sep {r['n_separable']}, f_P {r['f_P'] if r['f_P'] is None else round(r['f_P'], 3)})"
            for c, r in rec["reading"].items()) + f"; sinks in {rec['sink']['items_with_sinks']} items", flush=True)
    write_record(out / "steps.json", {"code": code_sha(), **st}, require=["init_head_max"])
    return 0


def cmd_inits(a) -> int:
    from core.records import write_record
    from trackS_subspace import s4p
    run, out = Path(a.run), Path(a.out) / "inits"
    torch, device, cfg, lhash, items, ids, grid, L = _items(run)
    for k in range(s4p.N_INIT):
        f = out / f"init{k}.json"
        if f.exists():
            continue
        w = _weights(run, None, k, cfg["arm"], device)
        rec = _one_step(w, ids, items, device, L, f"init{k}", 0, b7_beside=False)
        rec.update(code=code_sha(), arm=cfg["arm"], init_seed=k, items=items, library_hash=lhash)
        write_record(f, _clean(rec), require=["per_item"], allow_constant={"per_item": "an init may hold no kept pair"})
        print(f"init {k}: " + "; ".join(f"{c} {r['reading']} (kept {r['n_kept']}, sep {r['n_separable']})"
                                        for c, r in rec["reading"].items()), flush=True)
    return 0


def cmd_read(a) -> int:
    """Every run's steps under both floors, as the design's reading (seed 0) and beside (1, 2)."""
    from core.records import write_record
    out = Path(a.out)
    res = {"code": code_sha(), "design": "trackS_subspace/design-S4p.md Qc′; Amended 2026-12-17", "runs": {}}
    for name in QC_RUNS:
        d = out / name
        if not (d / "steps.json").exists():
            raise U3Refused(f"{d}: run `table` first")
        st = json.loads((d / "steps.json").read_text())
        gate = json.loads((d / "gate.json").read_text())
        r = {"gate": gate["verdict"], "floors": {}}
        for fl in ("amended", "frozen_0.1"):
            steps = st[fl]["steps"]
            if not steps:
                r["floors"][fl] = {"rise": None, "reading": "not placed (no induction rise under this floor)"}
                continue
            rows = {}
            for s in steps:
                x = json.loads((d / "steps" / f"step{s}.json").read_text())
                if x["code"] != res["code"]:
                    raise U3Refused(f"{d} step {s} under {x['code']}")
                rows[str(s)] = {c: {k: x["reading"][c][k] for k in ("reading", "f_P", "ci", "n_separable", "both_share", "cells")}
                                for c in CLASSES}
            r["floors"][fl] = {"rise": st[fl]["rise"], "steps": steps,
                               "reading": rows if gate["verdict"]["passed"] else "refused by its gate"}
        res["runs"][name] = r
    res["n_runs"] = len(res["runs"])
    write_record(out / "read.json", _clean(res), require=["n_runs"])
    for name, r in res["runs"].items():
        for fl, x in r["floors"].items():
            if isinstance(x["reading"], str):
                print(f"{name} [{fl}]: {x['reading']}")
                continue
            for s, row in x["reading"].items():
                print(f"{name} [{fl}] step {s}: " + "; ".join(f"{c} {row[c]['reading']}" for c in CLASSES))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("steps"); p.add_argument("--runs", nargs="+", required=True); p.add_argument("--u2", required=True)
    p.set_defaults(fn=cmd_steps)
    p = sub.add_parser("gate"); p.add_argument("--run", required=True); p.add_argument("--out", required=True)
    p.add_argument("--items", type=int, default=0, help="QUICK: the first N items only (written apart)")
    p.set_defaults(fn=cmd_gate)
    p = sub.add_parser("table"); p.add_argument("--run", required=True); p.add_argument("--out", required=True)
    p.add_argument("--u2", required=True); p.set_defaults(fn=cmd_table)
    p = sub.add_parser("inits"); p.add_argument("--run", required=True); p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_inits)
    p = sub.add_parser("read"); p.add_argument("--out", required=True); p.set_defaults(fn=cmd_read)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
