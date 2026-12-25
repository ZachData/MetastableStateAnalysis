"""
trackC_writeup/c10_u3_run.py — C10 U3, frozen 2026-12-15 (`design-C10.md` "U3: frozen", Blocked 233 D1 (a-eig),
D2 (c), D3 (a), D4 (a), D5 (a), the user's): every head's turn undone by the spectral flip (arm t,
`c10_u3.arm_t_eig`) on pythia-410m seed 0, read on S2's V, G and D against S2's doubly matched controls (all
heads), and the four 7d members' flip against flips of four other heads of their layers.

    METS_DATA=<main>/data python -m trackC_writeup.c10_u3_run run    # GPU; resumes per step
    METS_DATA=<main>/data python -m trackC_writeup.c10_u3_run read   # no GPU

Known answers refuse per step before any arm is run (the design's (i)–(v)). Tier 1, unregistered.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from trackB_circuit.b2a import N_HEADS, REPO, parse_head, seed_for
from trackC_writeup import c10_u1 as u1
from trackC_writeup.c10_u3 import _e2, arm_t_eig

OUT = u1.DATA / "trackC" / "c10" / "2026-12-15-u3"
SCORED = (1000, 2000, 4000, 143000)
BESIDE = (512,)
STEPS = BESIDE + SCORED
N_CTL = 40                      # draws 0–39; draw 40 is S2's G1 check
G1_MAX = 2                      # placed (S2's G1): at most 2 of the 8 (V, G × 4 steps) cells labelled
PANEL_V = {512: 56, 1000: 56, 2000: 61, 4000: 57, 143000: 70}   # S2's panel (`s2.panel_v`), known answer (ii)
E2_TOL, IMAG_TOL, CTL_TOL = 1e-9, 1e-8, 1e-6    # placed (design "U3: frozen" (iii), (iv))
N_READBACK = 20


class U3Error(RuntimeError):
    pass


def code_sha() -> str:
    """This module and the producers whose numbers it records (`LESSONS.md` 11)."""
    h = hashlib.sha256()
    for p in ("trackC_writeup/c10_u3_run.py", "trackC_writeup/c10_u3.py", "trackS_subspace/s2.py"):
        h.update((REPO / p).read_bytes())
    return h.hexdigest()[:12]


def members() -> List[Tuple[int, int]]:
    from trackS_subspace.s2 import G2_MEMBERS
    return [parse_head(m) for m in G2_MEMBERS[:4]]


def rnd_draws(n: int = N_CTL, n_heads: int = N_HEADS) -> List[List[Tuple[int, int]]]:
    """(b)'s null: per draw, each member replaced by a head of its own layer outside 7d's 10 catalogue
    heads, without replacement within the draw; the same draws at every step."""
    from trackS_subspace.s2 import G2_MEMBERS
    cat = {parse_head(m) for m in G2_MEMBERS}
    out = []
    for i in range(n):
        rng = np.random.default_rng(seed_for("c10u3-rnd", i))
        taken = set(cat)
        row = []
        for l, _ in members():
            h = int(rng.choice([h for h in range(n_heads) if (l, h) not in taken]))
            taken.add((l, h))
            row.append((l, h))
        out.append(row)
    return out


# ---------------------------------------------------------------- the arm per head, its known answers (pure)

def arm_head(f: Dict[str, np.ndarray]) -> Dict:
    """Arm t on one head: K′ and the known answers (iii): read-back E2, |Im λ| kept, T′ real."""
    Kp, cond, resid = arm_t_eig(f)
    U = np.linalg.qr(f["Bq"])[0]
    T = U.T @ f["K"] @ U
    ev, ev2 = np.linalg.eigvals(T), np.linalg.eigvals(U.T @ Kp @ U)
    n = np.linalg.norm(f["K"])
    return {"Kp": Kp, "Ub": U, "cond": cond, "resid": resid, "e2_before": _e2(ev), "e2_after": _e2(ev2),
            "imag_err": float(np.max(np.abs(np.sort(np.abs(ev.imag)) - np.sort(np.abs(ev2.imag)))) / max(n, 1e-300)),
            "edit": float(np.linalg.norm(Kp - f["K"]) / n), "norm": float(np.linalg.norm(Kp) / n)}


def arm_known_answers(arms: Dict[Tuple[int, int], Dict]) -> Dict:
    a = list(arms.values())
    worst = {"e2_after_min": float(min(x["e2_after"] for x in a)), "imag_err_max": float(max(x["imag_err"] for x in a)),
             "resid_max": float(max(x["resid"] for x in a)), "cond_max": float(max(x["cond"] for x in a))}
    worst["pass"] = bool(worst["e2_after_min"] >= 1 - E2_TOL and worst["imag_err_max"] <= IMAG_TOL
                         and worst["resid_max"] <= IMAG_TOL)
    return worst


def cores_for(frames: Sequence[Sequence[Dict]], arms: Dict[Tuple[int, int], Dict], which: Optional[set],
              kind: str = "t", step: int = 0, draw: int = 0) -> Tuple[List[np.ndarray], Dict]:
    """Per-layer (H, 2k, 2k) cores: ``kind`` t, gain or ctl on the heads in ``which`` (None: all), base
    elsewhere; and the edited heads' sizes. A control's two norms must equal the arm's (known answer (iv))."""
    from trackS_subspace.s2 import control_core, gain_core, sizes
    out, ed, nm = [], [], []
    for l, row in enumerate(frames):
        cs = []
        for h, f in enumerate(row):
            if which is not None and (l, h) not in which:
                cs.append(f["K"].copy())
                continue
            a = arms[(l, h)]
            if kind == "t":
                M = a["Kp"]
            elif kind == "gain":
                M = gain_core(f, a["Kp"])
            elif kind == "ctl":
                rng = np.random.default_rng(seed_for("c10u3-ctl", step, draw, l, h))
                M = control_core(f, a["Kp"], (a["Ub"], a["Ub"]), rng)
                d, n = sizes(f["K"], M)
                if max(abs(d - a["edit"]), abs(n - a["norm"])) > CTL_TOL:
                    raise U3Error(f"control {draw} at L{l}H{h}: norms {d:.6g}, {n:.6g} against the arm's "
                                  f"{a['edit']:.6g}, {a['norm']:.6g} (known answer (iv))")
            else:
                raise U3Error(f"unknown kind {kind}")
            d, n = sizes(f["K"], M)
            ed.append(d)
            nm.append(n)
            cs.append(M)
        out.append(np.stack(cs))
    return out, {"edit": ed, "norm": nm, "edit_sum": float(np.sum(ed))}


# ---------------------------------------------------------------- the pass (GPU)

def _fwd(model, ids):
    o = model(ids, output_hidden_states=True, output_attentions=True)
    out = (o.logits.float().cpu(), [h.cpu() for h in o.hidden_states])
    del o
    return out


def wiring_base(model, inp, heads) -> Dict:
    """Known answer (i): the hook at the base core reproduces the unhooked model (S2's G0 wiring, base half)."""
    import torch
    from trackS_subspace import s2
    feeds = dict(inp.v1, probe=inp.probe)
    rec = {}
    with torch.no_grad():
        ref = {p: _fwd(model, ids) for p, ids in feeds.items()}
        hook = s2.Hook(model, heads)
        try:
            for p, ids in feeds.items():
                lg, hs = _fwd(model, ids)
                rec[p] = {"logits": s2.rel_err(lg, ref[p][0]),
                          "hidden": max(s2.rel_err(a, b) for a, b in zip(hs, ref[p][1]))}
        finally:
            hook.close()
    worst = max(max(v.values()) for v in rec.values())
    return {"feeds": rec, "worst": worst, "pass": bool(worst <= s2.WIRING_TOL)}


def hook_readback(hook, heads, arms, step: int) -> Dict:
    """Known answer (v): on 20 heads the float32 core the hook holds maps to Q K′ Qᵀ within 1e-6 ‖K‖."""
    from trackS_subspace import s2
    rng = np.random.default_rng(seed_for("c10u3-readback", step))
    picks = sorted(rng.choice(len(arms), N_READBACK, replace=False).tolist())
    errs = []
    for p in picks:
        l, h = divmod(p, heads.H)
        f = heads.frames[l][h]
        Kr = s2.readback(hook, l, h)
        errs.append(float(np.linalg.norm(Kr - f["Q"] @ arms[(l, h)]["Kp"] @ f["Q"].T) / np.linalg.norm(f["K"])))
    return {"heads": [list(divmod(p, heads.H)) for p in picks], "err_max": max(errs),
            "pass": bool(max(errs) <= s2.READBACK_TOL)}


def member_ind(model, inp) -> Dict[str, float]:
    """Beside: each member's +1 induction score on the probe's second half (mean attention from i to
    i − N_REP + 1, i ≥ N_REP)."""
    import torch
    from trackS_subspace.s2 import N_REP
    with torch.no_grad():
        o = model(inp.probe, output_attentions=True)
        n = inp.probe.shape[1]
        i = torch.arange(N_REP, n, device=inp.probe.device)
        out = {f"L{l}H{h}": float(o.attentions[l][:, h, i, i - N_REP + 1].mean()) for l, h in members()}
        del o
    return out


def run(out: Path) -> None:
    import gc
    import torch
    from trackS_subspace import s2
    out.mkdir(parents=True, exist_ok=True)
    meta = {**s2.run_meta(), "design": "trackC_writeup/design-C10.md 'U3: frozen'", "code": code_sha(),
            "members": [f"L{l}H{h}" for l, h in members()], "rnd_draws": rnd_draws()}
    s2._save(out / "plan.json", meta)
    t0 = time.time()
    for step in STEPS:
        path = out / f"u3_{step}.json"
        rec = s2._resume(path, {"code": code_sha(), "step": step, "configs": {}, "sizes": {}, "known": {}, "beside": {}})
        if rec.get("done") or refusal(rec) is not None:      # a refused step stays refused (the design's exit)
            continue
        model, tok = s2.load(step)
        heads = s2.Heads(model)
        inp = s2.Inputs(tok, "cuda")
        try:
            _run_step(step, path, rec, model, heads, inp, t0, s2)
        except U3Refusal as e:
            # a failed known answer refuses this step only: recorded, then the next step runs (CodeRabbit on #484)
            s2._save(path, rec)
            print(f"step {step}: refused, {e}", flush=True)
        del model, heads, inp
        gc.collect()
        torch.cuda.empty_cache()
    print(f"run done ({time.time() - t0:.0f}s)", flush=True)


class U3Refusal(U3Error):
    """A known answer failed at one step: that step is refused, the others still run."""


def _known(rec: Dict, key: str, value: Dict, name: str, what: str) -> None:
    rec["known"][key] = value
    if not value["pass"]:
        raise U3Refusal(f"known answer {name} failed: {what}")


def _run_step(step: int, path: Path, rec: Dict, model, heads, inp, t0: float, s2) -> None:
    arms = {(l, h): arm_head(f) for l, h, f in heads.each()}
    ka = arm_known_answers(arms)
    _known(rec, "arm", ka, "(iii)", str(ka))
    if "wiring" not in rec["known"]:
        rec["known"]["wiring"] = wiring_base(model, inp, heads)
        s2._save(path, rec)
    w = rec["known"]["wiring"]
    _known(rec, "wiring", w, "(i)", f"worst {w['worst']:.2e}")
    hook = s2.Hook(model, heads)
    try:
        _run_arms(step, path, rec, model, heads, inp, hook, arms, t0, s2)
    finally:
        hook.close()


def _run_arms(step, path, rec, model, heads, inp, hook, arms, t0, s2) -> None:
    ps = s2._Pass(path, rec, model, inp, hook, t0)
    vb = rec["configs"]["base"]["V"]
    _known(rec, "base_v", {"V": vb, "panel": PANEL_V[step], "pass": vb == PANEL_V[step]}, "(ii)",
           f"base V {vb}, panel {PANEL_V[step]}")
    t_cores, sz = cores_for(heads.frames, arms, None, "t")
    hook.set(t_cores)
    rb = hook_readback(hook, heads, arms, step)
    _known(rec, "readback", rb, "(v)", f"{rb['err_max']:.2e}")
    # its own key: the plan loop below writes rec["sizes"][name] for "t" (LESSONS 2, 2026-12-15)
    rec["sizes"]["t_summary"] = s2.size_summary(sz["edit"]) | {"norm": s2.size_summary(sz["norm"]),
                                                               "e2_before_median": float(np.median([a["e2_before"] for a in arms.values()]))}
    hook.set(heads.cores("base")[0])
    rec["beside"].setdefault("ind", {})["base"] = member_ind(model, inp)
    for name, which, kind, draw in plan():
        if ps.has(name) and not missing_meta(rec, name):
            continue
        try:
            cores, szc = cores_for(heads.frames, arms, which, kind, step, draw)
        except U3Error as e:                                 # a control's norms off: known answer (iv)
            _known(rec, "ctl_norms", {"pass": False, "config": name, "why": str(e)}, "(iv)", str(e))
        if not ps.has(name):
            ps.run(name, cores)
        # a resumed configuration saved by ps.run before its sizes and scores were added gets them now
        # (CodeRabbit on #484): sizes from the cores, the induction scores under the same cores
        rec["sizes"][name] = {"edit_sum": szc["edit_sum"], "n": len(szc["edit"])}
        if name in ("t", "t_M"):
            hook.set(cores)
            rec["beside"]["ind"][name] = member_ind(model, inp)
        s2._save(path, rec)
    rec["known"]["ctl_norms"] = {"pass": True}
    rec["done"] = True
    s2._save(path, rec)
    print(f"step {step}: done, {len(rec['configs'])} configs ({time.time() - t0:.0f}s)", flush=True)


def plan() -> List[Tuple[str, Optional[set], str, int]]:
    """Every configuration after base, in run order: (name, heads edited or None for all, kind, draw)."""
    M = set(members())
    p: List[Tuple[str, Optional[set], str, int]] = [("t", None, "t", 0), ("g_t", None, "gain", 0)]
    p += [(f"ctl_{i}", None, "ctl", i) for i in range(N_CTL + 1)]
    p += [("t_M", M, "t", 0), ("g_M", M, "gain", 0)]
    p += [(f"rnd_{i}", set(row), "t", i) for i, row in enumerate(rnd_draws())]
    return p


def missing_meta(rec: Dict, name: str) -> bool:
    """A configuration counts as complete only with its size (and, for the two arms, its induction scores)."""
    return name not in rec["sizes"] or (name in ("t", "t_M") and name not in rec["beside"].get("ind", {}))


# ---------------------------------------------------------------- the reading (no GPU)

KNOWN = (("arm", "(iii)"), ("wiring", "(i)"), ("base_v", "(ii)"), ("readback", "(v)"), ("ctl_norms", "(iv)"))


def refusal(r: Dict) -> Optional[str]:
    """The design's per-step refusal: the first known answer recorded as failed, else None."""
    for k, name in KNOWN:
        if k in r.get("known", {}) and not r["known"][k]["pass"]:
            return f"known answer {name} failed"
    return None


def _load_recs(out: Path) -> Tuple[Dict[int, Dict], Dict[str, str], Dict[int, str]]:
    """Every step's record; a step that stopped on a failed known answer is refused (the design's exit), any
    other unfinished step refuses the read."""
    recs, shas, refused = {}, {}, {}
    for s in STEPS:
        p = out / f"u3_{s}.json"
        if not p.exists():
            raise U3Error(f"{p} missing")
        body = p.read_bytes()
        r = json.loads(body)
        shas[p.name] = hashlib.sha256(body).hexdigest()[:12]
        why = refusal(r)
        if why is not None:
            refused[s] = why
            continue
        if not r.get("done"):
            raise U3Error(f"{p} not done")
        recs[s] = r
    return recs, shas, refused


def g1(recs: Dict[int, Dict]) -> Dict:
    """The frozen gate: at most G1_MAX of the 2 × len(SCORED) cells labelled. A refused step's cells are unseen,
    so the gate passes only if it would pass with every unseen cell labelled (CodeRabbit on #484: a pass on the
    cells read alone is not the frozen rule)."""
    from trackS_subspace.s2 import label
    cells = {}
    for s in (s for s in SCORED if s in recs):
        c = recs[s]["configs"]
        for k in ("V", "G"):
            cells[f"{k}@{s}"] = label(c[f"ctl_{N_CTL}"][k], [c[f"ctl_{i}"][k] for i in range(N_CTL)])
    n = sum(v != "as its controls" for v in cells.values())
    unseen = 2 * len(SCORED) - len(cells)
    return {"cells": cells, "labelled": n, "of": 2 * len(SCORED), "unseen": unseen,
            "pass_on_read_cells": n <= G1_MAX, "pass": n + unseen <= G1_MAX}


def read_cells(recs: Dict[int, Dict], arm: str, gain: str, prefix: str, refused: Optional[str] = None,
               steps_refused: Optional[Dict[int, str]] = None, steps: Sequence[int] = STEPS) -> Dict:
    """Per step: V by S2's R1 label (description), G by S2's R2 rule, each against the 40 draws ``prefix``i; a
    step refused by a known answer is written as refused. ``steps``: X5b reads 143000 alone."""
    from trackS_subspace.s2 import cell, r1_read, r2_read
    out = {}
    for s in steps:
        if steps_refused and s in steps_refused:
            out[str(s)] = {"refused": steps_refused[s], "scored": s in SCORED}
            continue
        c = recs[s]["configs"]
        x, g = c[arm], c[gain]
        dctl = [c[f"{prefix}{i}"]["D"] for i in range(N_CTL)]
        row = {}
        for k in ("V", "G"):
            cl = cell(x[k], [c[f"{prefix}{i}"][k] for i in range(N_CTL)], gain=g[k], d=x["D"], d_ctl=dctl)
            rr = r1_read(cl) if k == "V" else r2_read(cl, c["base"]["G"])
            if refused:
                rr = {**rr, "read": False, "label": f"{rr['label']} (refused: {refused})"}
            row[k] = {**cl, **rr, "base": c["base"][k]}
        row["scored"] = s in SCORED
        out[str(s)] = row
    return out


def _nll(cfg: Dict) -> float:
    return float(np.mean(list(cfg["nll"].values())))


def beside_of(r: Dict) -> Dict:
    """One step's beside (no reading): v1 NLL of base, arms, gain arms, and the range over each arm's 40 draws (its
    rise over base too, the number the summary quotes); D's ratio to its controls'; sizes; induction scores."""
    c = r["configs"]
    out = {"ind": r["beside"].get("ind"), "sizes_t": r["sizes"].get("t_summary"),
           "edit_sum_t": r["sizes"]["t"]["edit_sum"], "edit_sum_M": r["sizes"]["t_M"]["edit_sum"],
           "edit_sum_rnd": [r["sizes"][f"rnd_{i}"]["edit_sum"] for i in range(N_CTL)],
           "nll": {k: _nll(c[k]) for k in ("base", "t", "g_t", "t_M", "g_M")}}
    base = out["nll"]["base"]
    for arm, prefix in (("t", "ctl_"), ("t_M", "rnd_")):
        x = [_nll(c[f"{prefix}{i}"]) for i in range(N_CTL)]
        d = [c[f"{prefix}{i}"]["D"] for i in range(N_CTL)]
        out[f"nll_{prefix}range"] = [min(x), max(x)]
        out[f"nll_rise_{arm}"] = out["nll"][arm] - base
        out[f"nll_rise_{prefix}range"] = [min(x) - base, max(x) - base]
        out[f"D_ratio_{arm}"] = [c[arm]["D"] / max(d), c[arm]["D"] / min(d)] if min(d) > 0 else None
    out["share_rnd_edit_above_M"] = float(np.mean(np.array(out["edit_sum_rnd"]) >= out["edit_sum_M"]))
    return out


def read(out: Path) -> Dict:
    recs, shas, refused = _load_recs(out)
    gate = g1(recs)
    ref = None if gate["pass"] else (f"G1 labelled {gate['labelled']} of {len(gate['cells'])} read, "
                                     f"{gate['unseen']} unseen (> {G1_MAX} of {gate['of']} possible)")
    res = {"code": code_sha(), "records": shas, "G1": gate, "steps_refused": {str(s): w for s, w in refused.items()},
           "all": read_cells(recs, "t", "g_t", "ctl_", ref, refused),
           "members": read_cells(recs, "t_M", "g_M", "rnd_", None, refused),
           "beside": {str(s): beside_of(recs[s]) for s in STEPS if s in recs}}
    for part in ("all", "members"):
        res[f"{part}_G_outcomes"] = {s: (f"refused: {refused[s]}" if s in refused else res[part][str(s)]["G"]["label"])
                                     for s in SCORED}
        res[f"{part}_G_values"] = [res[part][str(s)]["G"]["value"] for s in SCORED if s not in refused]
    res["n_steps_read"], res["n_steps_refused"] = len(recs), len(refused)
    from core.records import write_record
    # a read where every step is refused is still a report (its refusals), not an empty one (CodeRabbit on #484)
    req = ["all_G_values", "members_G_values"] if any(s in recs for s in SCORED) else ["n_steps_refused"]
    write_record(out / "readings.json", res, require=req)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.out)
    else:
        r = read(a.out)
        g = r["G1"]
        print(f"G1 {g['labelled']} of {len(g['cells'])} read cells labelled, {g['unseen']} unseen of {g['of']} "
              f"(pass {g['pass']}, at its worst case)")
        for s, b in r["beside"].items():
            print(f"beside {s}: NLL rise t {b['nll_rise_t']:+.3f} (controls {b['nll_rise_ctl_range'][0]:+.3f} to "
                  f"{b['nll_rise_ctl_range'][1]:+.3f}); t_M {b['nll_rise_t_M']:+.3f} (draws {b['nll_rise_rnd_range'][0]:+.3f} "
                  f"to {b['nll_rise_rnd_range'][1]:+.3f}); D ratio t {b['D_ratio_t']}; draws editing more than M "
                  f"{b['share_rnd_edit_above_M']:.2f}")
        for part in ("all", "members"):
            for s, row in r[part].items():
                if "refused" in row:
                    print(f"{part} {s}: refused ({row['refused']})")
                    continue
                print(f"{part} {s}: G {row['G']['value']:.3f} (base {row['G']['base']:.3f}; ctl "
                      f"[{row['G']['ctl']['min']:.3f}, {row['G']['ctl']['max']:.3f}]) → {row['G']['label']}; "
                      f"V {row['V']['value']} (base {row['V']['base']}; ctl [{row['V']['ctl']['min']:.0f}, "
                      f"{row['V']['ctl']['max']:.0f}]) → {row['V']['label']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
