"""
trackC_writeup/c10_u4.py — C10 U4, frozen 2026-12-15 by the user (Blocked 239: D1 (b) single layers, D2 (a) flip
and mirror, D3 (a) 20 damage-matched controls, D4 (a) 1000 and 4000, plus 143000 if X5b's W1 passes, D5 (a) one
unit; `design-C10.md` "U4: frozen"). On pythia-410m seed 0, per layer L and step: arm t flips the repulsive
(Re λ < 0) eigenvalues of every head of L on col(B) (U3's `arm_t_eig`), arm m (the mirror) flips the attractive ones
(Re λ > 0). Each is read on S2's G and V against 20 random edits of the same heads whose v1 NLL rise is matched to
the arm's (±10 %, bisection on the edit's scale). A calibration gate at 1000 runs first.

    METS_DATA=<main>/data python -m trackC_writeup.c10_u4 gate    # GPU, step 1000; must pass before `run`
    METS_DATA=<main>/data python -m trackC_writeup.c10_u4 run     # GPU; resumes per step and configuration
    METS_DATA=<main>/data python -m trackC_writeup.c10_u4 read    # no GPU

Tier 1, unregistered, description (S2's labeller; "specific" = G below every matched control).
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

from trackB_circuit.b2a import REPO, seed_for
from trackC_writeup import c10_u1 as u1
from trackC_writeup import c10_u3_run as u3
from trackC_writeup.c10_u3 import _e2, arm_t_eig

OUT = u1.DATA / "trackC" / "c10" / "2026-12-15-u4"
X5B = u1.DATA / "trackC" / "c10" / "2026-12-15-x5b" / "x5b_143000.json"
STEPS = (1000, 4000, 143000)        # 143000 only if X5b's W1 passed (D4 (a))
GATE_STEP = 1000
N_LAYERS, N_HEADS = 24, 16
N_CTL = 20                          # D3 (a)
MATCH_TOL = 0.10                    # placed (D3 (a)): a control's NLL rise within ±10 % of its arm's
MAX_EVAL = 8                        # placed (D3 (a)): NLL evaluations per control's bisection
MIN_MATCHED = 15                    # placed (D3 (a)): fewer matched controls refuses the cell
DAMAGE_FLOOR = 0.005                # placed (frozen table): below this NLL rise (nats) controls are size-matched
N_NULL, NULL_MIN = 5, 4             # placed (gate, corrected before output): 5 extra matched draws, ≥ 4 "as its controls"
C_MAX = 64.0                        # placed: the largest scale a control's direction is tried at
E2_TOL, IMAG_TOL = u3.E2_TOL, u3.IMAG_TOL


class U4Error(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for p in ("trackC_writeup/c10_u4.py", "trackC_writeup/c10_u3_run.py", "trackC_writeup/c10_u3.py",
              "trackS_subspace/s2.py"):
        h.update((REPO / p).read_bytes())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- arms and controls (CPU, weights only)

def arm_m_eig(f: Dict[str, np.ndarray]):
    """The mirror of `arm_t_eig`: every λ of T (K on col(B)) with Re λ > 0 becomes −Re λ + i Im λ."""
    U, R = np.linalg.qr(f["Bq"])
    T = R @ f["Cq"].T @ U
    lam, Q = np.linalg.eig(T)
    lam2 = np.where(lam.real > 0, -lam.real + 1j * lam.imag, lam)
    T2 = Q @ np.diag(lam2) @ np.linalg.inv(Q)
    resid = float(np.abs(T2.imag).max() / max(np.abs(T2.real).max(), 1e-300))
    return f["K"] + U @ (T2.real - T) @ U.T, float(np.linalg.cond(Q)), resid


def arm_head(f: Dict[str, np.ndarray], kind: str) -> Dict:
    """One head's arm (``t`` flip, ``m`` mirror) and its known answers: E2 after (1 for t, 0 for m), |Im λ| kept."""
    Kp, cond, resid = (arm_t_eig if kind == "t" else arm_m_eig)(f)
    U = np.linalg.qr(f["Bq"])[0]
    ev, ev2 = np.linalg.eigvals(U.T @ f["K"] @ U), np.linalg.eigvals(U.T @ Kp @ U)
    n = np.linalg.norm(f["K"])
    return {"Kp": Kp, "Ub": U, "cond": cond, "resid": resid, "e2_before": _e2(ev), "e2_after": _e2(ev2),
            "imag_err": float(np.max(np.abs(np.sort(np.abs(ev.imag)) - np.sort(np.abs(ev2.imag)))) / max(n, 1e-300)),
            "edit": float(np.linalg.norm(Kp - f["K"]) / n)}


def arm_ok(a: Dict, kind: str) -> bool:
    target = 1.0 if kind == "t" else 0.0
    return bool(abs(a["e2_after"] - target) <= E2_TOL and a["imag_err"] <= IMAG_TOL and a["resid"] <= IMAG_TOL)


def ctl_dir(f: Dict[str, np.ndarray], Kp: np.ndarray, span: Tuple[np.ndarray, np.ndarray],
            rng: np.random.Generator) -> np.ndarray:
    """A control's direction for one head: Gaussian in the arm's span, orthogonal to K's projection there (as
    `s2.control_core`'s N⊥), of norm ‖K′ − K‖ (so scale 1 matches the arm's edit size)."""
    from trackS_subspace.s2 import ip
    K = f["K"]
    Ww, Wr = span
    X = Ww @ rng.standard_normal((Ww.shape[1], Wr.shape[1])) @ Wr.T
    Kp_ = Ww @ (Ww.T @ K @ Wr) @ Wr.T
    if ip(Kp_, Kp_) > 0:
        X = X - ip(X, Kp_) / ip(Kp_, Kp_) * Kp_
    nx, nd = np.linalg.norm(X), np.linalg.norm(Kp - K)
    return X * (nd / nx) if nx > 0 else X * 0


def layer_cores(base: Sequence[np.ndarray], edits: Dict[Tuple[int, int], np.ndarray]) -> List[np.ndarray]:
    """The base cores with the given heads' cores replaced (every other head exactly its base core)."""
    out = [c.copy() for c in base]
    for (l, h), M in edits.items():
        out[l][h] = M
    return out


def match_scale(rise_at, target: float, tol: float = MATCH_TOL, max_eval: int = MAX_EVAL,
                c_max: float = C_MAX) -> Dict:
    """Bisection (in log scale after a doubling bracket from c = 1) for the scale whose NLL rise is within ±tol of
    ``target``; ``rise_at(c)`` is one NLL pass. Returns c, its rise, the evaluations and whether it matched."""
    lo, hi, n, c = None, None, 0, 1.0
    best = (np.inf, 1.0, None)
    while n < max_eval:
        r = rise_at(c)
        n += 1
        err = abs(r - target) / target
        if err < best[0]:
            best = (err, c, r)
        if err <= tol:
            return {"c": c, "rise": r, "evals": n, "matched": True}
        if r < target:
            lo = c
            c = c * 2 if hi is None else float(np.sqrt(c * hi))
            if c > c_max:
                break
        else:
            hi = c
            c = c / 2 if lo is None else float(np.sqrt(lo * c))
    return {"c": best[1], "rise": best[2], "evals": n, "matched": False}


# ---------------------------------------------------------------- the pass (GPU)

def nll_mean(model, inp) -> float:
    """v1's mean NLL only (as `s2.run_config`'s, without hidden states or the probe; S2's hook needs the
    attention weights, so they are asked for)."""
    import torch
    out = []
    with torch.no_grad():
        for ids in inp.v1.values():
            o = model(ids, output_attentions=True)
            lp = torch.log_softmax(o.logits[0, :-1].float(), -1)
            out.append(float(-lp.gather(-1, ids[0, 1:, None]).mean()))
            del o
    return float(np.mean(out))


def _nll(cfg: Dict) -> float:
    return float(np.mean(list(cfg["nll"].values())))


def readback_err(hook, heads, edits: Dict[Tuple[int, int], np.ndarray]) -> float:
    from trackS_subspace import s2
    errs = [float(np.linalg.norm(s2.readback(hook, l, h) - heads.frames[l][h]["Q"] @ M @ heads.frames[l][h]["Q"].T)
                  / np.linalg.norm(heads.frames[l][h]["K"])) for (l, h), M in edits.items()]
    return max(errs)


def run_arm(name: str, edits: Dict, spans: Dict, step: int, ps, rec: Dict, model, inp, hook, heads, base,
            nll_base: float, seed_key: str, prefix: str = "ctl", n: int = None) -> None:
    """One arm and its 20 damage-matched controls (or size-matched below the damage floor), saved as they come.
    ``prefix``/``n``: the gate's extra null draws (``null``, N_NULL) use the same matching under their own key."""
    from trackS_subspace import s2
    if not ps.has(name):
        cores = layer_cores(base, edits)
        hook.set(cores)
        rb = readback_err(hook, heads, edits)
        rec["known"].setdefault("readback_cells", {})[name] = rb
        if rb > s2.READBACK_TOL:
            # a marker u3.refusal() recognises, so the reader reports the step as refused, not "not done" (CodeRabbit on #485)
            u3._known(rec, "readback", {"cell": name, "err": rb, "tol": s2.READBACK_TOL, "pass": False}, "(v)",
                      f"at {name}: {rb:.2e}")
        ps.run(name, cores)
    target = _nll(rec["configs"][name]) - nll_base
    floor = target < DAMAGE_FLOOR
    rec["match"].setdefault(name, {"target": target, "floor": floor, "ctl": {}})
    rec["match"][name].setdefault(prefix, {})
    for d in range(N_CTL if n is None else n):
        cname = f"{name}_{prefix}_{d}"
        if ps.has(cname):
            continue
        dirs = {}
        for (l, h), M in edits.items():
            f = heads.frames[l][h]
            rng = np.random.default_rng(seed_for(seed_key, step, d, l, h))
            dirs[(l, h)] = ctl_dir(f, M, spans[(l, h)], rng)

        def cores_at(c):
            return layer_cores(base, {lh: heads.frames[lh[0]][lh[1]]["K"] + c * D for lh, D in dirs.items()})

        if floor:
            m = {"c": 1.0, "rise": None, "evals": 0, "matched": True, "size_matched": True}
        else:
            def rise_at(c):
                hook.set(cores_at(c))
                return nll_mean(model, inp) - nll_base
            m = match_scale(rise_at, target)
        rec["match"][name][prefix][str(d)] = m
        ps.run(cname, cores_at(m["c"]))


def members_zero(heads) -> Tuple[Dict, Dict]:
    """The gate's planted effect: the four 7d members' cores set to zero; controls drawn in each head's whole frame."""
    edits, spans = {}, {}
    for l, h in u3.members():
        K = heads.frames[l][h]["K"]
        edits[(l, h)] = np.zeros_like(K)
        I = np.eye(K.shape[0])
        spans[(l, h)] = (I, I)
    return edits, spans


def layer_arm(heads, l: int, kind: str) -> Tuple[Dict, Dict, Dict]:
    edits, spans, ka = {}, {}, {"pass": True, "heads": {}}
    for h in range(N_HEADS):
        f = heads.frames[l][h]
        a = arm_head(f, kind)
        ok = arm_ok(a, kind)
        ka["heads"][h] = {k: a[k] for k in ("e2_before", "e2_after", "imag_err", "resid", "cond", "edit")} | {"pass": ok}
        ka["pass"] = ka["pass"] and ok
        if a["edit"] > 0:
            edits[(l, h)] = a["Kp"]
            spans[(l, h)] = (a["Ub"], a["Ub"])
    return edits, spans, ka


def _open_step(step: int, path: Path, check_wiring: bool = True):
    """Load, the known answers that come before any arm ((i) wiring, or X5b's W1 at 143000; (ii) base V)."""
    from trackS_subspace import s2
    rec = s2._resume(path, {"code": code_sha(), "step": step, "configs": {}, "sizes": {}, "known": {}, "beside": {},
                            "match": {}})
    model, tok = s2.load(step)
    heads = s2.Heads(model)
    inp = s2.Inputs(tok, "cuda")
    if step == 143000:
        x = json.loads(X5B.read_text()) if X5B.exists() else {}
        w1 = x.get("known", {}).get("W1", {})
        rec["known"]["wiring"] = {"from": "X5b W1 (float64)", "worst": w1.get("worst"), "pass": bool(w1.get("pass"))}
    elif check_wiring and "wiring" not in rec["known"]:
        rec["known"]["wiring"] = u3.wiring_base(model, inp, heads)
    s2._save(path, rec)
    u3._known(rec, "wiring", rec["known"]["wiring"], "(i)", f"worst {rec['known']['wiring'].get('worst')}")
    hook = s2.Hook(model, heads)
    t0 = time.time()
    ps = s2._Pass(path, rec, model, inp, hook, t0)
    vb = rec["configs"]["base"]["V"]
    try:
        u3._known(rec, "base_v", {"V": vb, "panel": u3.PANEL_V[step], "pass": vb == u3.PANEL_V[step]}, "(ii)",
                  f"base V {vb}, panel {u3.PANEL_V[step]}")
    except u3.U3Refusal:
        # saved before leaving, so the reader reports a refused step; the caller's cleanup starts only after we return
        # (CodeRabbit on #485)
        s2._save(path, rec)
        hook.close()
        raise
    return rec, model, heads, inp, hook, ps


def gate(out: Path) -> Dict:
    """The calibration gate at 1000 (frozen table): planted effect, the members zeroed against their own
    damage-matched controls, must read G below every one; planted null, N_NULL further matched draws (their own
    seeds), each read against the 20, must read G "as its controls" in ≥ NULL_MIN. (The first rule, each control
    against the other 19, always gives 18 of 20: the extremes are always extreme. Caught by the smoke test.)"""
    import torch
    from trackS_subspace import s2
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"gate_{GATE_STEP}.json"
    rec, model, heads, inp, hook, ps = _open_step(GATE_STEP, path)
    try:
        base = heads.cores("base")[0]
        nll_base = _nll(rec["configs"]["base"])
        edits, spans = members_zero(heads)
        run_arm("z", edits, spans, GATE_STEP, ps, rec, model, inp, hook, heads, base, nll_base, "c10u4-gate")
        run_arm("z", edits, spans, GATE_STEP, ps, rec, model, inp, hook, heads, base, nll_base, "c10u4-gate-null",
                prefix="null", n=N_NULL)
        rec["gate"] = g = gate_read(rec)
        s2._save(path, rec)
    finally:
        hook.close()
    del model, heads, inp
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps(g), flush=True)
    return g


def gate_read(rec: Dict) -> Dict:
    from trackS_subspace.s2 import label
    c = rec.get("configs") or {}
    z = (rec.get("match") or {}).get("z") or {}
    want = [f"z_ctl_{d}" for d in range(N_CTL) if (z.get("ctl") or {}).get(str(d), {}).get("matched")] \
        + [f"z_null_{j}" for j in range(N_NULL) if (z.get("null") or {}).get(str(j), {}).get("matched")]
    # a calibration stopped part way, at a control or a null draw, is unfinished (CodeRabbit on #486, rounds 1 and 2)
    have_all = (all(str(d) in (z.get("ctl") or {}) for d in range(N_CTL))
                and all(str(j) in (z.get("null") or {}) for j in range(N_NULL)))
    if not have_all or "target" not in z or any(k not in c for k in ["z", "base", *want]):
        # an unfinished calibration (e.g. saved by _open_step before a wiring refusal) is "not passed", not a KeyError
        # (CodeRabbit on #485 round 4)
        return {"pass": False, "refused": "the calibration record is unfinished (a match or a matched draw's config "
                                          "is missing)"}
    # only the matched controls are the reference, as in read_cell (CodeRabbit on #485; the recorded gate had 20 of 20)
    ctl = [c[f"z_ctl_{d}"]["G"] for d in range(N_CTL) if rec["match"]["z"]["ctl"][str(d)]["matched"]]
    matched = len(ctl)
    if matched < MIN_MATCHED:
        return {"pass": False, "matched": matched, "refused": f"{matched} matched controls (< {MIN_MATCHED})"}
    null_matched = sum(bool(m["matched"]) for m in rec["match"]["z"].get("null", {}).values())
    eff = label(c["z"]["G"], ctl)
    nm = rec["match"]["z"].get("null", {})
    null = sum(label(c[f"z_null_{j}"]["G"], ctl) == "as its controls" for j in range(N_NULL)
               if nm.get(str(j), {}).get("matched"))           # an unmatched null draw does not count
    return {"effect_G": c["z"]["G"], "ctl_G_min": min(ctl), "base_G": c["base"]["G"], "effect_label": eff,
            "null_as_controls": int(null), "null_of": N_NULL, "null_matched": null_matched, "matched": matched,
            "target_rise": rec["match"]["z"]["target"],
            "pass": bool(eff == "lower" and null >= NULL_MIN and matched >= MIN_MATCHED)}


def run(out: Path) -> None:
    import torch
    from trackS_subspace import s2
    # the decision is re-derived from the stored draws under the current rule, never the stored "pass" (a rule change,
    # such as matched-only controls, can reject a gate an earlier revision accepted; CodeRabbit on #485)
    gp = out / f"gate_{GATE_STEP}.json"
    g = gate_read(json.loads(gp.read_text())) if gp.exists() else {}
    if not g.get("pass"):
        raise U4Error(f"the calibration gate has not passed ({g}); U4 does not run (frozen table)")
    for step in STEPS:
        path = out / f"u4_{step}.json"
        if path.exists():
            r = json.loads(path.read_text())
            if r.get("done") or u3.refusal(r) is not None:
                continue
        if step == 143000 and not (X5B.exists() and json.loads(X5B.read_text())["known"]["W1"]["pass"]):
            s2._save(path, {"code": code_sha(), "step": step, "configs": {}, "known": {"wiring": {
                "from": "X5b W1 (float64)", "pass": False, "worst": None}}, "skipped": "X5b's W1 did not pass (D4 (a))"})
            print("143000: skipped, X5b's W1 did not pass", flush=True)
            continue
        try:
            rec, model, heads, inp, hook, ps = _open_step(step, path)
        except u3.U3Refusal as e:
            print(f"step {step}: refused before any arm, {e}", flush=True)
            continue
        try:
            base = heads.cores("base")[0]
            nll_base = _nll(rec["configs"]["base"])
            for l in range(N_LAYERS):
                for kind in ("t", "m"):
                    name = f"{kind}_L{l}"
                    edits, spans, ka = layer_arm(heads, l, kind)
                    rec["known"].setdefault("arm_cells", {})[name] = {"pass": ka["pass"]}
                    if not ka["pass"]:
                        rec["refused_cells"] = {**rec.get("refused_cells", {}), name: "known answer (iii)"}
                        continue
                    if not edits:
                        rec["empty_cells"] = sorted(set(rec.get("empty_cells", [])) | {name})
                        continue
                    run_arm(name, edits, spans, step, ps, rec, model, inp, hook, heads, base, nll_base, f"c10u4-{kind}")
                    s2._save(path, rec)
            rec["done"] = True
            s2._save(path, rec)
            print(f"step {step}: done, {len(rec['configs'])} configs", flush=True)
        except u3.U3Refusal as e:
            s2._save(path, rec)
            print(f"step {step}: refused, {e}", flush=True)
        finally:
            hook.close()
        # the hook, the pass and the base cores hold the model too: without them the next step's load ran out of
        # the 3080's memory (12-15 19:06, step 4000 opening after 1000 finished; LESSONS 3)
        del model, heads, inp, hook, ps
        base = None
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- the reading (no GPU)

def read_cell(rec: Dict, name: str) -> Dict:
    """One (layer, arm) cell: G by S2's R2 and V by R1 against its matched controls; "specific" = G below them all."""
    from trackS_subspace.s2 import cell, r1_read, r2_read
    c, m = rec["configs"], rec["match"][name]
    keep = [d for d in range(N_CTL) if m["ctl"][str(d)]["matched"]]
    out = {"target_rise": m["target"], "size_matched": m["floor"], "n_matched": len(keep)}
    if len(keep) < MIN_MATCHED:
        out["refused"] = f"{len(keep)} matched controls (< {MIN_MATCHED})"
        return out
    x = c[name]
    dctl = [c[f"{name}_ctl_{d}"]["D"] for d in keep]
    for k in ("V", "G"):
        cl = cell(x[k], [c[f"{name}_ctl_{d}"][k] for d in keep], d=x["D"], d_ctl=dctl)
        rr = r1_read(cl) if k == "V" else r2_read(cl, c["base"]["G"])
        out[k] = {**cl, **rr, "base": c["base"][k]}
    g_ctl = np.median([c[f"{name}_ctl_{d}"]["G"] for d in keep])
    out["specific"] = bool(out["G"]["raw"] == "lower")
    out["specific_excess"] = float((x["G"] - g_ctl) / c["base"]["G"]) if c["base"]["G"] else None
    return out


def read(out: Path) -> Dict:
    from core.records import write_record
    gp = out / f"gate_{GATE_STEP}.json"
    gb = gp.read_bytes()
    res = {"code": code_sha(), "records": {gp.name: hashlib.sha256(gb).hexdigest()[:12]},
           "gate": gate_read(json.loads(gb)), "steps": {}}
    if not res["gate"].get("pass"):
        raise U4Error(f"the gate does not pass under the current rule: {res['gate']}")
    res["gate_as_stored"] = json.loads(gb).get("gate")   # recorded beside, not compared: the derived gate decides (#486)
    for step in STEPS:
        p = out / f"u4_{step}.json"
        if not p.exists():
            raise U4Error(f"{p} missing")
        body = p.read_bytes()
        res["records"][p.name] = hashlib.sha256(body).hexdigest()[:12]
        rec = json.loads(body)
        if rec.get("skipped") or u3.refusal(rec) is not None:
            res["steps"][str(step)] = {"refused": rec.get("skipped") or u3.refusal(rec)}
            continue
        if not rec.get("done"):
            raise U4Error(f"{p} not done")
        cells = {}
        for l in range(N_LAYERS):
            for kind in ("t", "m"):
                name = f"{kind}_L{l}"
                if name in rec.get("refused_cells", {}):
                    cells[name] = {"refused": rec["refused_cells"][name]}
                elif name in rec.get("empty_cells", []):
                    cells[name] = {"empty": True}
                else:
                    cells[name] = read_cell(rec, name)
        res["steps"][str(step)] = {"cells": cells, "base_G": rec["configs"]["base"]["G"],
                                   "specific": {k: sorted(n for n, x in cells.items() if x.get("specific") and n.startswith(k))
                                                for k in ("t", "m")}}
    res["excess_values"] = [x["specific_excess"] for s in res["steps"].values() for x in s.get("cells", {}).values()
                            if x.get("specific_excess") is not None]
    # an all-refused read has no excesses and still writes its refusals; equal excesses are a valid answer
    # (CodeRabbit on #484)
    write_record(out / "readings.json", res, require=[("excess_values",)] if res["excess_values"] else [("gate", "effect_G")],
                 allow_constant={"excess_values": "equal excesses across cells are a valid answer"})
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=("gate", "run", "read"))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if a.cmd == "gate":
        g = gate(a.out)
        return 0 if g["pass"] else 3
    if a.cmd == "run":
        run(a.out)
        return 0
    r = read(a.out)
    print("gate", json.dumps(r["gate"]))
    for s, x in r["steps"].items():
        if "refused" in x:
            print(f"{s}: refused ({x['refused']})")
            continue
        print(f"{s}: specific flip {x['specific']['t']}, mirror {x['specific']['m']}")
        for name, c in x["cells"].items():
            if "G" in c:
                print(f"  {name}: rise {c['target_rise']:+.4f}{' (size-matched)' if c['size_matched'] else ''}; "
                      f"G {c['G']['value']:.3f} (ctl [{c['G']['ctl']['min']:.3f}, {c['G']['ctl']['max']:.3f}]) → "
                      f"{c['G']['label']}; V {c['V']['value']} → {c['V']['label']}; excess {c['specific_excess']:+.4f}")
            else:
                print(f"  {name}: {c}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
