"""B7′ (c), which tokens the kept partners are (`trackB_circuit/design-B7pc.md`, frozen 2026-12-05
by Claude on the user's delegation after `/challenge-pr` on #458; Blocked 219 (a), 220).

Three stages, each refusing on a mismatch:

1. ``rows`` (GPU): per step 1000–143000, each prompt's stored attention through `b7p_sink.sink_stage`
   (the same drop as unit 2; S_q must equal the record's keys, each file's sha256 the record's), then,
   for every mid cell with entering heads, the jointly condensed rows of each (entering head h,
   prompt q) with h* = the record's ``heads.hstar[q][h]``: query i, partner k at l, partner k′ at
   l + 1, kept (k = k′), and k's class. **GR**: per cell Σ kept / Σ joint must equal the record's P
   to 1e-12 and Σ joint its ``joint_rows``. Written to ``rows<S>.npz`` with a manifest.
2. ``gate`` (CPU): GN and GE on the row tables' persistent mid cells, with planted kept labels; the
   real labels are not loaded (the loader drops them).
3. ``read`` (CPU): refuses unless the gate passed on the same row tables (sha256), then the
   composition, D_T, readings, summaries, leave-one-cell-out and the beside columns.

**Choices the design left open, fixed here before any output:**
(1) Classes, in order (design "Objects"): self k = i; prev k = i − 1; dup k < i, t[k] = t[i]; ind
t[k − 1] = t[i]; word: k is not a delimiter and no token of k + 1 … i is a break (a break starts with
whitespace or is a delimiter), k < i − 1 by the order ("the word k is in": a delimiter k is in
no word; found by the code test before any output); delim: the decoded token, stripped, holds no letter or digit
(`str.isalnum` on any character; whitespace-only included); other. Token strings by
`tokenizer.decode([id])`.
(2) "Persistent mid cells": l in `b7p_sink.MIDDLE` with unit 2's description "depth-local
persistence" or "frozen across depth". The 13–15 band: l ∈ {13, 14}; R cells: description
"rerouting"; both beside, any description but "not read".
(3) Strata are (l, h, q); a stratum with N = 0 is absent. Per prompt q the numerator Σ (a n₀ − b n₁)/N
and the denominator Σ n₁ n₀ / N are summed, so a bootstrap draw with multiplicities M is
(M @ num) / (M @ den), and a share is (M @ a) / (M @ n₁).
(4) Draws: `b7_activity.draws(7, 2000, seed_for("B7", "read", step))`, unit 2's, row 0 the sample
(unit 1; its GN failed). **Unit 1b:** the delete-one-prompt jackknife with t₆ (`INTERVAL`,
`jk_matrix`, `_iv_jk`; design "Unit 1b").
(5) "Too few": Σ (a + b) < 50 on the sample, or the sample's denominator is 0; its interval is
recorded as null (a defined absence, not a NaN).
(6) GN's plant: within a stratum, uniform random priorities, the n₁ lowest kept; seeds
`seed_for("B7pc", "GN", step, s)`. GE's: Efraimidis–Spirakis keys U^(1/w), w = e^Δ for class T and
1 otherwise, the n₁ largest kept (successive weighted draws without replacement, Wallenius-like);
seeds `seed_for("B7pc", "GE", T, Δ, step, s)`. A class is eligible for GE at a step with ≥ 200
rows (a + b) in the persistent cells.
(7) Summaries (design): "kept more" / "switched more" at ≥ 6 of 8 steps; "none" with no
reading either way; "mixed" with both; otherwise "lean". The leave-one-cell-out drops, at each step, the persistent cell with the most joint rows.
(9) Token ids are each run's stored tokens (`geometry.json`, through `p1e_energy_field.u2_attn.token_ids`,
which refuses a token that does not round-trip), not the prompt re-tokenised: the runs truncate at 512
(`homer_iliad` tokenises to 562); their length must equal the record's n (found by the first run's
refusal, before any row was written).
(10) GN's spread over seeds: each class's false readings per seed, summed over the 8 steps.
(11) *Post hoc, after #459's `/challenge-pr` (finding 1):* `read --exclude self,prev` drops the
pairs at offsets 0 and 1 (positional, what N0 counts) before strata are formed and re-reads the
rest with the same rules; written as `read_excl-self-prev.json`, flagged post hoc, outside the
family. `read` also flags summaries carried by one cell and classes with no positive control
(finding 3).
(8) Top tokens beside: the 10 most frequent decoded kept-partner tokens per step, with counts.

NUMERICS: attention float64 on the GPU as unit 2 (the partners must match it exactly); counts are
integers; statistics float64 on the CPU.

Tier 1: exploratory, unregistered, description.
    python -m trackB_circuit.b7pc_types rows --out <dir> [--steps 1000,143000]
    python -m trackB_circuit.b7pc_types gate --rows <dir> --out <dir>
    python -m trackB_circuit.b7pc_types read --rows <dir> --gate <gate.json> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from core.records import write_record
from trackA_force.a1a import V1, prompts_hash, run_dir
from trackB_circuit import b7_activity as b7
from trackB_circuit import b7p_sink as bp
from trackB_circuit.b2a import seed_for

ROW_FROM = b7.ROW_FROM
UNIT2 = bp.DATA / "b7p/2026-12-05-unit2"
UNIT2_CODE = "bd83612f33fe"
STEPS = (1000, 2000, 4000, 8000, 16000, 32000, 54000, 143000)
CLASSES = ("self", "prev", "dup", "ind", "word", "delim", "other")
PERSIST = ("depth-local persistence", "frozen across depth")
BAND = (13, 14)
MIN_ROWS = b7.MIN_JOINT                    # design (placed, B7's MIN_JOINT): "too few"
N_BOOT = b7.N_BOOT
GN_SEEDS = 200                             # design (#458 finding 3)
GE_SEEDS = 10                              # design
GE_DELTAS = (0.5, 1.0, 2.0)                # design
GE_MIN = 200                               # design: a class eligible for GE at a step
GE_PASS = 0.8                              # design: at Δ = 2
GN_GATED_N = 200                           # design: a class's GN bar applies at n ≥ 200
SUMMARY_MIN = 6                            # design: "at ≥ 6 of the 8 steps"
OFFSET_BINS = ((0, 0), (1, 1), (2, 4), (5, 16), (17, 64), (65, 10 ** 9))
COLS = ("l", "h", "q", "i", "k", "k2", "kept", "cls")


class B7pcError(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- classes

def token_strings(ids: Sequence[int], tok) -> List[str]:
    return [tok.decode([t]) for t in ids]


def breaks(strs: Sequence[str]) -> np.ndarray:
    """A token that starts a new word: it starts with whitespace, or it is a delimiter."""
    return np.array([(s[:1].isspace()) or is_delim(s) for s in strs], dtype=bool)


def is_delim(s: str) -> bool:
    return not any(c.isalnum() for c in s.strip())


def classify(ids: np.ndarray, strs: Sequence[str], i: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Choice 1: each (query i, partner k ≤ i) pair's class index into CLASSES, first that applies."""
    ids = np.asarray(ids)
    i, k = np.asarray(i, dtype=np.int64), np.asarray(k, dtype=np.int64)
    if (k < 0).any() or (k > i).any():
        raise B7pcError("a partner outside 0..i")
    brk = breaks(strs).astype(np.int64)
    cb = np.concatenate([[0], np.cumsum(brk)])            # cb[j] = breaks in 0..j−1
    delim = np.array([is_delim(s) for s in strs], dtype=bool)
    out = np.full(i.shape, CLASSES.index("other"), dtype=np.int8)
    done = np.zeros(i.shape, dtype=bool)

    def put(mask, name):
        nonlocal done
        m = mask & ~done
        out[m] = CLASSES.index(name)
        done |= m

    put(k == i, "self")
    put(k == i - 1, "prev")
    put((k < i) & (ids[k] == ids[i]), "dup")
    put((k >= 1) & (ids[np.maximum(k - 1, 0)] == ids[i]), "ind")
    put((k < i) & ~delim[k] & ((cb[i + 1] - cb[k + 1]) == 0), "word")
    put(delim[k], "delim")
    return out


# ---------------------------------------------------------------- stage 1: rows

def _record(step: int) -> Dict:
    rec = json.loads((UNIT2 / f"step{step}.json").read_text())
    if rec.get("code") != UNIT2_CODE or rec.get("prompts_hash") != prompts_hash():
        raise B7pcError(f"unit 2 record {step}: code {rec.get('code')}, prompts {rec.get('prompts_hash')}")
    return rec


def step_rows(step: int, device: str, tok) -> Dict:
    from p1e_energy_field.u2_attn import token_ids
    torch = b7._torch()
    rec = _record(step)
    ids = {p: token_ids(tok, run_dir(step, p)) for p in V1}           # choice 9
    parts, hashes = [], {}
    for q, p in enumerate(V1):
        A = b7.load_attn(run_dir(step, p) / "attentions.npz", device, hashes)
        if A.shape[-1] != rec["n"][q] or len(ids[p]) != rec["n"][q]:
            raise B7pcError(f"{step} {p}: n {A.shape[-1]} / {len(ids[p])} against the record's {rec['n'][q]}")
        st = bp.sink_stage(A)
        keys = [x["key"] for x in rec["sinks"][p]["keys"]]
        if st["rule"]["keys"] != keys:
            raise B7pcError(f"{step} {p}: S_q {st['rule']['keys']} against the record's {keys}")
        parts.append(st["part"].to("cpu").numpy().astype(np.int32))
        del A, st
        if device != "cpu":
            torch.cuda.empty_cache()
    moved = [k for k, v in hashes.items() if rec["sha256"].get(k) != v]
    if moved or len(hashes) != len(V1):
        raise B7pcError(f"{step}: input hashes differ from unit 2's ({moved[:1]})")
    strs = {p: token_strings(ids[p], tok) for p in V1}
    cols = {c: [] for c in COLS}
    cells, gr = [], []
    for c in rec["cells"]:
        l = c["l"]
        enter = c["heads"]["enter"]
        hstar = c["heads"]["hstar"]
        ag = jt = 0
        for q, p in enumerate(V1):
            part = parts[q]
            pos = np.arange(ROW_FROM, ROW_FROM + part.shape[-1])
            for h in range(len(enter)):
                if not enter[h]:
                    continue
                a, b = part[l, h], part[l + 1, hstar[q][h]]
                J = (a >= 0) & (b >= 0)
                if not J.any():
                    continue
                i, k, k2 = pos[J], a[J], b[J]
                kept = k == k2
                ag += int(kept.sum())
                jt += int(J.sum())
                n = int(J.sum())
                for name, v in (("l", np.full(n, l)), ("h", np.full(n, h)), ("q", np.full(n, q)),
                                ("i", i), ("k", k), ("k2", k2), ("kept", kept),
                                ("cls", classify(np.asarray(ids[p]), strs[p], i, k))):
                    cols[name].append(v)
        if sum(enter) == 0:
            continue
        P_rec, J_rec = c.get("P"), c["joint_rows"]          # a cell unit 2 did not read has no P
        P_new = ag / jt if jt else None
        ok = (jt == J_rec) and (P_rec is None or (P_new is not None and abs(P_new - P_rec) <= 1e-12))
        g = {"l": l, "joint": jt, "joint_record": J_rec, "equal": bool(ok)}
        if P_rec is not None:                               # unread cells: joint rows only
            g.update({"P": P_new, "P_record": P_rec})
        gr.append(g)
        cells.append({"l": l, "description": c["description"], "joint_rows": J_rec})
    arr = {k: (np.concatenate(v) if v else np.zeros(0)).astype(np.int64 if k != "kept" else bool)
           for k, v in cols.items()}
    tokens = {p: [s for s in strs[p]] for p in V1}
    return {"arr": arr, "cells": cells, "gr": gr, "hashes": hashes, "tokens": tokens}


def cmd_rows(a) -> int:
    from transformers import AutoTokenizer
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m")
    steps = [int(s) for s in a.steps.split(",")] if a.steps else list(STEPS)
    man = {"code": code_sha(), "b7p_code": bp.code_sha(), "unit2": str(UNIT2), "prompts_hash": prompts_hash(),
           "steps": {}}
    for step in steps:
        t0 = time.time()
        r = step_rows(step, a.device, tok)
        bad = [g for g in r["gr"] if not g["equal"]]
        f = out / f"rows{step}.npz"
        np.savez_compressed(f, **r["arr"])
        man["steps"][str(step)] = {"rows": int(r["arr"]["l"].size), "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                                   "cells": r["cells"], "GR": r["gr"], "GR_pass": not bad,
                                   "tokens": r["tokens"], "input_sha256": r["hashes"]}
        print(f"step {step}: {r['arr']['l'].size} rows, GR {'pass' if not bad else f'FAIL {len(bad)}'}, "
              f"{time.time() - t0:.0f}s", flush=True)
        if bad:
            write_record(out / "manifest.json", man, require=("steps",))
            raise B7pcError(f"step {step}: GR fails on {len(bad)} cells (first l = {bad[0]['l']})")
    write_record(out / "manifest.json", man, require=("steps",))
    return 0


# ---------------------------------------------------------------- statistics

def load_rows(rows_dir: Path, step: int, labels: bool) -> Dict:
    man = json.loads((rows_dir / "manifest.json").read_text())
    m = man["steps"][str(step)]
    f = rows_dir / f"rows{step}.npz"
    if hashlib.sha256(f.read_bytes()).hexdigest() != m["sha256"]:
        raise B7pcError(f"rows{step}.npz differs from its manifest")
    with np.load(f) as z:
        arr = {k: z[k] for k in z.files if labels or k not in ("kept", "k2")}
    return {"arr": arr, "cells": m["cells"], "tokens": m["tokens"], "manifest": man}


def cell_set(cells: Sequence[Dict], which: str) -> List[int]:
    if which == "persistent":
        return [c["l"] for c in cells if c["l"] in bp.MIDDLE and c["description"] in PERSIST]
    if which == "band":
        return [c["l"] for c in cells if c["l"] in BAND and c["description"] != "not read"]
    if which == "R":
        return [c["l"] for c in cells if c["l"] in bp.MIDDLE and c["description"] == "rerouting"]
    raise ValueError(which)


def strata(arr: Dict, ls: Sequence[int]) -> Dict:
    """Index of each row's stratum (l, h, q) within the rows of cells `ls`, and the row mask."""
    m = np.isin(arr["l"], ls)
    key = (arr["l"][m] * 1000 + arr["h"][m]) * 10 + arr["q"][m]
    u, inv = np.unique(key, return_inverse=True)
    return {"mask": m, "inv": inv, "n": u.size, "q_of": (u % 10).astype(np.int64)}


def sums(cls: np.ndarray, kept: np.ndarray, st: Dict, Q: int = 7) -> Dict[str, np.ndarray]:
    """Per prompt and class: num (Q, T), den (Q,), a (Q, T), n1 (Q,), ab (Q, T) — choice 3."""
    T = len(CLASSES)
    S = st["n"]
    a = np.zeros((S, T))
    b = np.zeros((S, T))
    np.add.at(a, (st["inv"][kept], cls[kept]), 1)
    np.add.at(b, (st["inv"][~kept], cls[~kept]), 1)
    n1, n0 = a.sum(1), b.sum(1)
    N = n1 + n0
    num_s = (a * n0[:, None] - b * n1[:, None]) / N[:, None]
    den_s = n1 * n0 / N
    oh = np.zeros((S, Q))
    oh[np.arange(S), st["q_of"]] = 1
    return {"num": oh.T @ num_s, "den": oh.T @ den_s, "a": oh.T @ a, "n1": oh.T @ n1, "ab": oh.T @ (a + b)}


def _iv(x: np.ndarray):
    v = x[1:][np.isfinite(x[1:])]
    if v.size == 0:
        return None
    lo, hi = np.percentile(v, [2.5, 97.5])
    return [float(lo), float(hi)]


T_6 = 2.446911851144969                   # t₀.₉₇₅ with 6 degrees of freedom (unit 1b)
INTERVAL = "jackknife"                     # unit 1b (design "Unit 1b"); unit 1 used "bootstrap"


def jk_matrix(Q: int = 7) -> np.ndarray:
    """Row 0 the sample (all prompts), row q + 1 every prompt but q (unit 1b)."""
    M = np.ones((Q + 1, Q))
    M[np.arange(1, Q + 1), np.arange(Q)] = 0
    return M


def _iv_jk(x: np.ndarray):
    """θ ± t₆ · SE, SE² = (Q − 1)/Q Σ (θ₍₋q₎ − θ̄)² (unit 1b); None if any value is not finite."""
    if not np.isfinite(x).all():
        return None
    v = x[1:]
    Q = v.size
    se = np.sqrt((Q - 1) / Q * ((v - v.mean()) ** 2).sum())
    return [float(x[0] - T_6 * se), float(x[0] + T_6 * se)]


def readings(sm: Dict, M: np.ndarray) -> List[Dict]:
    """D_T, its interval and reading per class (choice 5), with the composition and keep rate."""
    with np.errstate(invalid="ignore", divide="ignore"):
        D = (M @ sm["num"]) / (M @ sm["den"])[:, None]
        comp = (M @ sm["a"]) / (M @ sm["n1"])[:, None]
        keep = (M @ sm["a"]) / (M @ sm["ab"])
    out = []
    for t, name in enumerate(CLASSES):
        few = sm["ab"][:, t].sum() < MIN_ROWS or sm["den"].sum() == 0
        ivf = _iv_jk if INTERVAL == "jackknife" else _iv
        iv = None if few else ivf(D[:, t])
        if few or iv is None:
            r = "too few"
        elif iv[0] > 0:
            r = "kept more"
        elif iv[1] < 0:
            r = "switched more"
        else:
            r = "no difference shown"
        out.append({"class": name, "reading": r, "rows": int(sm["ab"][:, t].sum()),
                    "D": None if few else float(D[0, t]), "D_ci": iv,
                    "share_kept": float(comp[0, t]) if np.isfinite(comp[0, t]) else None,
                    "share_kept_ci": ivf(comp[:, t]),
                    "keep_rate": float(keep[0, t]) if np.isfinite(keep[0, t]) else None,
                    "keep_rate_ci": ivf(keep[:, t])})
    return out


def draws_np(step: int) -> np.ndarray:
    """The interval's rows: unit 1's bootstrap draws, or (unit 1b) the jackknife's."""
    if INTERVAL == "jackknife":
        return jk_matrix(len(V1))
    return b7.draws(len(V1), N_BOOT, seed_for("B7", "read", step), "cpu").numpy()


# ---------------------------------------------------------------- stage 2: the gate

def plant_null(st: Dict, n1_s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    pri = rng.random(st["inv"].size)
    return _lowest(st["inv"], pri, n1_s)


def plant_effect(st: Dict, n1_s: np.ndarray, cls: np.ndarray, t: int, delta: float,
                 rng: np.random.Generator) -> np.ndarray:
    w = np.where(cls == t, np.exp(delta), 1.0)
    key = rng.random(st["inv"].size) ** (1.0 / w)
    return _lowest(st["inv"], -key, n1_s)


def _lowest(inv: np.ndarray, pri: np.ndarray, n1_s: np.ndarray) -> np.ndarray:
    """Per stratum, the n₁ rows of lowest priority are kept."""
    order = np.lexsort((pri, inv))
    s_sorted = inv[order]
    start = np.searchsorted(s_sorted, np.arange(n1_s.size))
    rank = np.arange(order.size) - start[s_sorted]
    kept = np.zeros(inv.size, dtype=bool)
    kept[order[rank < n1_s[s_sorted]]] = True
    return kept


def cmd_gate(a) -> int:
    rows_dir = Path(a.rows)
    out = Path(a.out)
    gn = {name: {"n": 0, "false": 0, "per_seed_false": [0] * GN_SEEDS} for name in CLASSES}
    ge = {name: {str(d): {"n": 0, "kept_more": 0} for d in GE_DELTAS} for name in CLASSES}
    man = None
    gr_ok = True
    for step in STEPS:
        R = load_rows(rows_dir, step, labels=False)
        man = R["manifest"]
        gr_ok &= bool(man["steps"][str(step)]["GR_pass"])
        arr = R["arr"]
        ls = cell_set(R["cells"], "persistent")
        st = strata(arr, ls)
        cls = arr["cls"][st["mask"]].astype(np.int64)
        # n₁ per stratum from the labels, read here only as counts (the record's P, design "gate")
        with np.load(rows_dir / f"rows{step}.npz") as z:
            kept_real = z["kept"][st["mask"]]
        n1_s = np.bincount(st["inv"], weights=kept_real, minlength=st["n"]).astype(np.int64)
        del kept_real
        M = draws_np(step)
        for s in range(GN_SEEDS):
            rng = np.random.default_rng(seed_for("B7pc", "GN", step, s))
            kept = plant_null(st, n1_s, rng)
            for r in readings(sums(cls, kept, st), M):
                if r["reading"] == "too few":
                    continue
                g = gn[r["class"]]
                f = r["reading"] in ("kept more", "switched more")
                g["n"] += 1
                g["false"] += f
                g["per_seed_false"][s] += f
        rows_t = np.bincount(cls, minlength=len(CLASSES))
        for t, name in enumerate(CLASSES):
            if rows_t[t] < GE_MIN:
                continue
            for d in GE_DELTAS:
                for s in range(GE_SEEDS):
                    rng = np.random.default_rng(seed_for("B7pc", "GE", name, d, step, s))
                    kept = plant_effect(st, n1_s, cls, t, d, rng)
                    r = readings(sums(cls, kept, st), M)[t]
                    e = ge[name][str(d)]
                    e["n"] += 1
                    e["kept_more"] += r["reading"] == "kept more"
        print(f"gate step {step}: {st['mask'].sum()} rows, {st['n']} strata", flush=True)
    for name, g in gn.items():                              # a class never eligible has no rate
        if g["n"]:
            g["rate"] = g["false"] / g["n"]
            g["bar"] = float(0.05 + 2 * np.sqrt(0.05 * 0.95 / g["n"]))
        g["gated"] = g["n"] >= GN_GATED_N
        g["pass"] = (not g["gated"]) or g["rate"] <= g["bar"]
    for name, e in ge.items():
        for d, x in e.items():
            if x["n"]:
                x["rate"] = x["kept_more"] / x["n"]
    ge_top = {name: e[str(GE_DELTAS[-1])] for name, e in ge.items() if e[str(GE_DELTAS[-1])]["n"]}
    ge_pass = all(x["rate"] >= GE_PASS for x in ge_top.values()) and bool(ge_top)
    rec = {"code": code_sha(), "interval": INTERVAL, "rows": str(rows_dir), "rows_sha256": {s: man["steps"][s]["sha256"] for s in man["steps"]},
           "GR_pass": gr_ok, "GN": gn, "GE": ge, "GN_pass": all(g["pass"] for g in gn.values()),
           "GE_pass": ge_pass}
    rec["pass"] = bool(rec["GR_pass"] and rec["GN_pass"] and rec["GE_pass"])
    write_record(out / "gate.json", rec, require=("GN", "GE"))
    print(json.dumps({"pass": rec["pass"], "GR": gr_ok, "GN": {k: (v.get("rate"), v.get("bar"), v["n"]) for k, v in gn.items()},
                      "GE@2": {k: v["rate"] for k, v in ge_top.items()}}, default=str))
    return 0


# ---------------------------------------------------------------- stage 3: the read

def _offset_bin(off: np.ndarray) -> np.ndarray:
    out = np.zeros(off.shape, dtype=np.int64)
    for j, (lo, hi) in enumerate(OFFSET_BINS):
        out[(off >= lo) & (off <= hi)] = j
    return out


def read_step(rows_dir: Path, step: int, exclude: Sequence[int] = ()) -> Dict:
    R = load_rows(rows_dir, step, labels=True)
    arr, M = R["arr"], draws_np(step)
    if exclude:                                              # choice 11 (post hoc, #459 finding 1)
        keep = ~np.isin(arr["cls"], list(exclude))
        arr = {k: v[keep] for k, v in arr.items()}
    res = {"step": step}
    for which in ("persistent", "band", "R"):
        ls = cell_set(R["cells"], which)
        if not ls:
            res[which] = {"cells": [], "readings": None}
            continue
        st = strata(arr, ls)
        cls = arr["cls"][st["mask"]].astype(np.int64)
        kept = arr["kept"][st["mask"]]
        sm = sums(cls, kept, st)
        x = {"cells": ls, "rows": int(st["mask"].sum()), "kept": int(kept.sum()), "readings": readings(sm, M)}
        if which == "persistent":
            jr = {c["l"]: c["joint_rows"] for c in R["cells"]}
            big = max(ls, key=lambda l: jr[l])
            if len(ls) > 1:
                ls2 = [l for l in ls if l != big]
                st2 = strata(arr, ls2)
                x["leave_out"] = {"l": big, "readings": readings(
                    sums(arr["cls"][st2["mask"]].astype(np.int64), arr["kept"][st2["mask"]], st2), M)}
            x["per_prompt"] = {p: (sm["a"][q] / sm["n1"][q]).tolist() if sm["n1"][q] else None
                               for q, p in enumerate(V1)}
            off = (arr["i"] - arr["k"])[st["mask"]]
            ob = _offset_bin(off)
            x["offsets"] = [{"bin": list(OFFSET_BINS[j]), "kept": int(((ob == j) & kept).sum()),
                             "switched": int(((ob == j) & ~kept).sum())} for j in range(len(OFFSET_BINS))]
            toks: Dict[str, int] = {}
            qq, kk = arr["q"][st["mask"]][kept], arr["k"][st["mask"]][kept]
            for q, k in zip(qq.tolist(), kk.tolist()):
                s = R["tokens"][V1[q]][k]
                toks[s] = toks.get(s, 0) + 1
            x["top_tokens"] = sorted(toks.items(), key=lambda kv: -kv[1])[:10]
        res[which] = x
    return res


def summaries(steps: Sequence[Dict], key: str = "readings") -> Dict[str, str]:
    out = {}
    for t, name in enumerate(CLASSES):
        rs = [s["persistent"][key][t]["reading"] if key == "readings" else s["persistent"]["leave_out"]["readings"][t]["reading"]
              for s in steps if s["persistent"].get("readings") and (key == "readings" or "leave_out" in s["persistent"])]
        km, sw = rs.count("kept more"), rs.count("switched more")
        out[name] = ("kept more" if km >= SUMMARY_MIN else "switched more" if sw >= SUMMARY_MIN
                     else "none" if km + sw == 0 else "mixed" if km and sw else "lean")
        out[name] += f" ({km} kept more, {sw} switched more of {len(rs)})"
    return out


def flags(summary: Dict[str, str], leave_out: Dict[str, str], gate: Dict) -> Dict[str, List[str]]:
    """#459 finding 3: a summary carried by one cell (its label changes with the largest cell left
    out), and a class with no positive control (never eligible for GE)."""
    top = str(GE_DELTAS[-1])
    out = {}
    for name in CLASSES:
        f = []
        if summary[name].split(" (")[0] != leave_out[name].split(" (")[0]:
            f.append("carried by one cell")
        if not gate["GE"][name][top]["n"]:
            f.append("no positive control")
        out[name] = f
    return out


def cmd_read(a) -> int:
    rows_dir = Path(a.rows)
    gate = json.loads(Path(a.gate).read_text())
    if not gate.get("pass"):
        raise B7pcError("the gate did not pass")
    if gate.get("code") != code_sha():
        raise B7pcError(f"gate code {gate.get('code')} against {code_sha()}")
    man = json.loads((rows_dir / "manifest.json").read_text())
    if {s: man["steps"][s]["sha256"] for s in man["steps"]} != gate["rows_sha256"]:
        raise B7pcError("row tables differ from the gate's")
    excl = [CLASSES.index(c) for c in a.exclude.split(",")] if a.exclude else []
    steps = [read_step(rows_dir, s, excl) for s in STEPS]
    rec = {"code": code_sha(), "rows": str(rows_dir), "gate": str(a.gate), "unit2": str(UNIT2),
           "prompts_hash": prompts_hash(), "classes": list(CLASSES), "steps": steps,
           "summary": summaries(steps), "summary_leave_out": summaries(steps, "leave_out")}
    rec["flags"] = flags(rec["summary"], rec["summary_leave_out"], gate)
    if excl:
        rec["excluded"] = [CLASSES[t] for t in excl]
        rec["post_hoc"] = ("pairs of the excluded classes dropped before strata are formed; chosen after "
                           "the full read was seen (#459's /challenge-pr, finding 1), not gated as a family")
    # "too few" readings hold null by choice 5 (a defined absence), so the row counts are required
    rec["persistent_rows"] = {str(x["step"]): x["persistent"]["rows"] for x in steps}
    rec["persistent_kept"] = {str(x["step"]): x["persistent"]["kept"] for x in steps}
    name = "read.json" if not excl else f"read_excl-{'-'.join(rec['excluded'])}.json"
    write_record(Path(a.out) / name, rec, require=("persistent_rows", "persistent_kept"))
    print(json.dumps({"summary": rec["summary"], "leave_out": rec["summary_leave_out"], "flags": rec["flags"]}, indent=1))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("--out", required=True)
    r.add_argument("--steps", default="")
    r.add_argument("--device", default="cuda")
    g = sub.add_parser("gate")
    g.add_argument("--rows", required=True)
    g.add_argument("--out", required=True)
    d = sub.add_parser("read")
    d.add_argument("--rows", required=True)
    d.add_argument("--gate", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--exclude", default="", help="post hoc: classes whose pairs are dropped (choice 11)")
    a = ap.parse_args(argv)
    return {"rows": cmd_rows, "gate": cmd_gate, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
