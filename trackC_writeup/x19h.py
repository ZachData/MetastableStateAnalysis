"""X19h: the IOI floor and the OV turn on one axis (`design-X19h.md`).

    METS_DATA=<main>/data python -m trackC_writeup.x19h control   # GPU; IOI at 143000 only (pre-freeze control)
    METS_DATA=<main>/data python -m trackC_writeup.x19h e2        # CPU; C10 U1's E2 at the steps it lacks
    METS_DATA=<main>/data python -m trackC_writeup.x19h ioi       # GPU; IOI at every step
    METS_DATA=<main>/data python -m trackC_writeup.x19h preflight # CPU; tools.design_preflight values
    METS_DATA=<main>/data python -m trackC_writeup.x19h gate      # CPU
    METS_DATA=<main>/data python -m trackC_writeup.x19h read      # CPU

Tier 1, unregistered, description.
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
from trackB_circuit.b2a import REPO
from trackC_writeup import c10_u1 as u1

OUT = u1.DATA / "trackC" / "x19h" / "2026-12-19"
E2_OLD = u1.OUT / "e2" / "pythia-410m"
STEPS = (256, 512, 1000, 2000, 3000, 4000, 5000, 7000, 8000, 9000, 11000, 13000, 15000, 16000, 32000, 143000)
SEED = 19124
N_PROMPTS = 400
N_BOOT = 2000
N_SETS = 2000
GATE_LO, GATE_HI = 1000, 3000               # placed: the floor must sit here (arXiv 2610.04119: 2000 at 410M)
CONTROL_ACC = 0.8                           # placed: IOI accuracy at 143000 at least this (the instrument works)
DECISION_P = 0.025                          # placed: the head-set rank test's level, each side
N_HEADS, N_LAYERS = 16, 24
#: arXiv 2610.04119 App. D.1 Table 3: the frozen 410M copying set (verbatim, 17 heads)
COPYING = ("L11H8", "L19H10", "L17H6", "L13H5", "L16H15", "L12H4", "L17H13", "L10H14", "L16H2", "L14H7", "L14H0",
           "L20H4", "L10H0", "L10H9", "L16H7", "L11H14", "L11H1")
SUPPRESSOR = "L12H12"

NAMES = ("Mary", "John", "Tom", "James", "Alice", "Bob", "Sarah", "David", "Michael", "Lisa", "Paul", "Mark",
         "Anna", "Kate", "Peter", "Daniel", "Laura", "Emma", "Jack", "Rose", "Steve", "Linda", "George", "Susan")
PLACES = ("store", "park", "school", "office", "hospital", "restaurant", "garden", "station")
OBJECTS = ("drink", "book", "ring", "gift", "letter", "bag", "key", "ball")
TEMPLATES = (
    "When {X} and {Y} went to the {P}, {S} gave a {O} to",
    "After {X} and {Y} went to the {P}, {S} gave a {O} to",
    "While {X} and {Y} were working at the {P}, {S} gave a {O} to",
    "Then, {X} and {Y} went to the {P}. {S} gave a {O} to",
    "Friends {X} and {Y} found a {O} at the {P}. {S} gave it to",
    "When {X} and {Y} got a {O} at the {P}, {S} decided to give it to",
    "Then, {X} and {Y} were thinking about going to the {P}. {S} wanted to give a {O} to",
    "After the lunch, {X} and {Y} went to the {P}. {S} gave a {O} to",
)


class X19hError(RuntimeError):
    pass


def hname(l: int, h: int) -> str:
    return f"L{l}H{h}"


def head_index(name: str) -> int:
    l, h = name[1:].split("H")
    return int(l) * N_HEADS + int(h)


# ---------------------------------------------------------------- the IOI set (pure)


def ioi_set(seed: int = SEED, n: int = N_PROMPTS) -> List[Dict]:
    """n prompts, half ABBA (IO first in the pair), half BABA; S repeats, IO is the answer."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        t = TEMPLATES[i % len(TEMPLATES)]
        a, b = rng.choice(len(NAMES), 2, replace=False)
        io, s = NAMES[a], NAMES[b]
        order = "ABBA" if (i // len(TEMPLATES)) % 2 == 0 else "BABA"
        x, y = (io, s) if order == "ABBA" else (s, io)
        text = t.format(X=x, Y=y, S=s, P=PLACES[rng.integers(len(PLACES))], O=OBJECTS[rng.integers(len(OBJECTS))])
        out.append({"text": text, "io": io, "s": s, "order": order, "template": i % len(TEMPLATES)})
    return out


def set_sha(items: Sequence[Dict]) -> str:
    return hashlib.sha256(json.dumps(list(items), sort_keys=True).encode()).hexdigest()[:12]


def name_ids(tok) -> Dict[str, int]:
    """Each name's single token with a leading space; refuses a name that splits."""
    out = {}
    for nm in NAMES:
        ids = tok(" " + nm, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise X19hError(f"name {nm!r} is {len(ids)} tokens")
        out[nm] = ids[0]
    return out


# ---------------------------------------------------------------- statistics (pure)


def acc_ci(ld: np.ndarray, rng, n_boot: int = N_BOOT) -> Tuple[float, float, float]:
    """Accuracy (share of logit differences > 0) and its 2.5/97.5 % bootstrap over prompts."""
    ok = (np.asarray(ld) > 0).astype(float)
    b = rng.choice(ok, (n_boot, ok.size)).mean(1)
    return float(ok.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def floor_step(acc: Dict[int, float]) -> int:
    """The step of lowest accuracy (the earliest on a tie)."""
    return min(sorted(acc), key=lambda s: (acc[s], s))


def colocation(t_ioi: int, t_ov: int) -> str:
    return "same window" if abs(np.log2(t_ioi / t_ov)) <= 1.0 else "apart"


def set_diff(e2: np.ndarray, members: Sequence[int]) -> float:
    """A = P(a member's E2 < another head's E2) (ties ½), one step's (384,) vector: 0.5 for an exchangeable set,
    above it for a set more repulsive than the rest (the preflight's best of median, mean and this; 12-19)."""
    m = np.zeros(e2.size, bool)
    m[list(members)] = True
    a, b = e2[m][:, None], e2[~m][None, :]
    return float((a < b).mean() + 0.5 * (a == b).mean())


def set_rank(e2: np.ndarray, members: Sequence[int], rng, n_sets: int = N_SETS) -> Dict:
    """The members' D against n_sets random sets of the same size: p_low = P(random ≤ real), p_high = P(≥)."""
    real = set_diff(e2, members)
    k = len(members)
    null = np.array([set_diff(e2, rng.choice(e2.size, k, replace=False)) for _ in range(n_sets)])
    return {"A": real, "p_high": float((1 + (null >= real).sum()) / (n_sets + 1)),
            "p_low": float((1 + (null <= real).sum()) / (n_sets + 1)),
            "null_q": [float(q) for q in np.percentile(null, [2.5, 50, 97.5])]}


def set_label(r: Dict) -> str:
    """Description only (the preflight refuses this statistic's power; design "Beside")."""
    if r["p_high"] <= DECISION_P:
        return "more repulsive"
    if r["p_low"] <= DECISION_P:
        return "less repulsive"
    return "no difference"


# ---------------------------------------------------------------- code identity


def meas_sha() -> str:
    h = hashlib.sha256()
    for f in (ioi_set, name_ids, ioi_pass, e2_pass):
        h.update(inspect.getsource(f).encode())
    h.update(repr({"STEPS": STEPS, "SEED": SEED, "N": N_PROMPTS, "NAMES": NAMES, "T": TEMPLATES}).encode())
    return h.hexdigest()[:12]


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/x19h.py").read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- passes


def ioi_pass(model, tok, items: Sequence[Dict]) -> np.ndarray:
    """Logit(IO) − logit(S) at the last position, per prompt."""
    import torch
    ids = name_ids(tok)
    out = []
    with torch.no_grad():
        for it in items:
            enc = tok(it["text"], return_tensors="pt")["input_ids"].to(model.device)
            lg = model(enc).logits[0, -1].float()
            out.append(float(lg[ids[it["io"]]] - lg[ids[it["s"]]]))
    return np.asarray(out)


def e2_pass(step: int) -> List[List[float]]:
    from trackC_writeup.c4_read import load_local
    p = u1.snapshot(u1.RUNS["pythia-410m"]["hub"], "pythia-410m", step)
    m = load_local(p, "cpu")
    e2 = u1.head_e2(m)
    del m
    return e2


def run_control(out: Path) -> Dict:
    from trackS_subspace import s2
    items = ioi_set()
    model, tok = s2.load(143000)
    ld = ioi_pass(model, tok, items)
    a, lo, hi = acc_ci(ld, np.random.default_rng(SEED))
    rec = {"step": 143000, "acc": a, "ci": [lo, hi], "mean_ld": float(ld.mean()), "set": set_sha(items),
           "meas": meas_sha(), "code": code_sha(), "ld": ld.tolist()}
    write_record(out / "control_143000.json", rec, require=(("ld",),))
    print(json.dumps({k: rec[k] for k in ("acc", "ci", "mean_ld", "set")}))
    return rec


def run_ioi(out: Path) -> None:
    import gc
    import torch
    from trackS_subspace import s2
    items = ioi_set()
    for step in STEPS:
        f = out / "ioi" / f"step{step}.json"
        if f.exists():
            if json.loads(f.read_text()).get("meas") != meas_sha():
                raise X19hError(f"{f}: another measurement")
            continue
        t0 = time.time()
        model, tok = s2.load(step)
        ld = ioi_pass(model, tok, items)
        write_record(f, {"step": step, "ld": ld.tolist(), "set": set_sha(items), "meas": meas_sha(),
                         "code": code_sha()}, require=(("ld",),))
        print(json.dumps({"step": step, "acc": float((ld > 0).mean()), "s": round(time.time() - t0, 1)}), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def run_e2(out: Path) -> None:
    for step in STEPS:
        f = out / "e2" / f"step{step}.json"
        if f.exists():
            continue
        t0 = time.time()
        e2 = e2_pass(step)
        write_record(f, {"step": step, "e2": e2, "meas": meas_sha(), "code": code_sha(),
                         "producer": u1.producer_sha()}, require=(("e2",),), indent=None)
        print(json.dumps({"step": step, "median": round(float(np.median(e2)), 4), "s": round(time.time() - t0, 1)}),
              flush=True)


def load_e2(out: Path, step: int) -> np.ndarray:
    """One cell's E2, refused unless written by this measurement (`/challenge-pr` on #489 round 2)."""
    rec = json.loads((out / "e2" / f"step{step}.json").read_text())
    if rec.get("meas") != meas_sha() or rec.get("step") != step:
        raise X19hError(f"e2 step {step}: written by another measurement ({rec.get('meas')}) or step")
    return np.ravel(rec["e2"])


# ---------------------------------------------------------------- preflight, gate, read


def preflight(a) -> int:
    """tools.design_preflight values for the head-set statistic, on steps the design does not score (0, 32000)."""
    rng = np.random.default_rng(SEED + 1)
    k = len(COPYING)
    e0 = np.ravel(json.loads((E2_OLD / "step0.json").read_text())["e2"])
    e32 = np.ravel(json.loads((E2_OLD / "step32000.json").read_text())["e2"])
    rand = lambda e: [set_diff(e, rng.choice(e.size, k, replace=False)) for _ in range(500)]   # noqa: E731
    members = [head_index(n) for n in COPYING]
    planted = {}
    for i, dose in enumerate((0.0, 0.05, 0.1, 0.2)):
        vals = []
        for _ in range(60):
            s = rng.choice(e32.size, k, replace=False)
            e = e32.copy()
            e[s] = e[s] - dose                     # a shift toward repulsive (E2 lower)
            vals.append(set_diff(e, s))
        planted[str(i)] = vals
    vals = {"statistic": "A = P(E2 of a 17-set member < E2 of another head), one step",
            "direction": "greater", "nulls": {"step0": rand(e0), "random": rand(e32)}, "moved_marks": ["step0"],
            "trained": rand(e32), "trained_step": "32000",
            "scored_steps": [str(s) for s in STEPS if GATE_LO <= s <= GATE_HI], "planted": planted, "bounds": [0, 1],
            "n_null_draws": N_SETS, "decision_p": DECISION_P}
    del members
    p = Path(a.out) / "preflight_values.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(vals))   # json-writer: tools.design_preflight's input, not a record
    print(p)
    return 0


def _ioi(out: Path) -> Dict[int, np.ndarray]:
    items = ioi_set()
    res = {}
    for step in STEPS:
        r = json.loads((out / "ioi" / f"step{step}.json").read_text())
        if r.get("meas") != meas_sha() or r.get("set") != set_sha(items):
            raise X19hError(f"ioi step {step}: another measurement or prompt set")
        res[step] = np.asarray(r["ld"])
    return res


def known_e2(out: Path) -> Dict:
    """Our E2 against C10 U1's records where both exist."""
    dev = {}
    for step in STEPS:
        f = E2_OLD / f"step{step}.json"
        if f.exists():
            dev[str(step)] = float(np.max(np.abs(load_e2(out, step) - np.ravel(json.loads(f.read_text())["e2"]))))
    ok = bool(dev) and max(dev.values()) <= 1e-9
    return {"max_abs_dev": dev, "ok": ok}


def rule(acc: Dict[int, Tuple[float, float, float]], med_e2: Dict[int, float]) -> Dict:
    t_ioi = floor_step({s: a[0] for s, a in acc.items()})
    replicated = GATE_LO <= t_ioi <= GATE_HI and acc[t_ioi][2] < 0.5
    t_ov = floor_step(med_e2)
    return {"t_ioi": t_ioi, "acc_at_t_ioi": list(acc[t_ioi]), "replicated": bool(replicated), "t_ov": t_ov,
            "reading": colocation(t_ioi, t_ov) if replicated else "not replicated"}


def gate(a) -> int:
    out = Path(a.out)
    ka = known_e2(out)
    ctl = json.loads((out / "control_143000.json").read_text())
    res = {"known_e2": ka, "control_acc": ctl["acc"], "control_ok": ctl["acc"] >= CONTROL_ACC,
           "passes": bool(ka["ok"] and ctl["acc"] >= CONTROL_ACC), "meas": meas_sha(), "code": code_sha()}
    write_record(out / "gate.json", res, require=(("control_acc",),), allow_constant={"control_acc": "one number"})
    print(json.dumps(res))
    return 0 if res["passes"] else 1


def read(a) -> int:
    from scipy.stats import spearmanr
    out = Path(a.out)
    g = json.loads((out / "gate.json").read_text())
    if not g["passes"] or g["meas"] != meas_sha():
        raise X19hError("the gate did not pass on this measurement")
    items = ioi_set()
    order = np.array([it["order"] for it in items])
    lds = _ioi(out)
    rng = np.random.default_rng(SEED)
    acc = {s: acc_ci(ld, rng) for s, ld in lds.items()}
    E = {s: load_e2(out, s) for s in STEPS}
    med = {s: float(np.median(E[s])) for s in STEPS}
    res = rule(acc, med)
    members = [head_index(n) for n in COPYING]
    rng2 = np.random.default_rng(SEED + 2)
    cells = {}
    for s in STEPS:
        sr = set_rank(E[s], members, rng2)
        cells[str(s)] = {"acc": list(acc[s]), "mean_ld": float(lds[s].mean()),
                         "acc_ABBA": float((lds[s][order == "ABBA"] > 0).mean()),
                         "acc_BABA": float((lds[s][order == "BABA"] > 0).mean()),
                         "median_e2": med[s], "turned_share": float((E[s] < 0.5).mean()),
                         "suppressor_e2": float(E[s][head_index(SUPPRESSOR)]),
                         "copying_median_e2": float(np.median(E[s][members])),
                         "copying_set": {**sr, "label": set_label(sr)}}
    rho = spearmanr([acc[s][0] for s in STEPS], [med[s] for s in STEPS])
    res.update({"design": "trackC_writeup/design-X19h.md", "code": code_sha(), "meas": meas_sha(),
                "cells": cells, "spearman_acc_vs_median_e2": [float(rho.statistic), float(rho.pvalue)],
                "gate_sha256": hashlib.sha256((out / "gate.json").read_bytes()).hexdigest()})
    write_record(out / "reading.json", res, require=(("cells",),))
    print(json.dumps({k: res[k] for k in ("reading", "t_ioi", "acc_at_t_ioi", "t_ov", "spearman_acc_vs_median_e2")}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("control", "e2", "ioi", "preflight", "gate", "read"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "control":
        run_control(out)
    elif a.cmd == "e2":
        run_e2(out)
    elif a.cmd == "ioi":
        run_ioi(out)
    elif a.cmd == "preflight":
        return preflight(a)
    elif a.cmd == "gate":
        return gate(a)
    else:
        return read(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
