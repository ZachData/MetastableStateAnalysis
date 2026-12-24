"""
trackC_writeup/x19cp.py — X19c′, frozen 2026-12-24 (`design-X19cp.md`; Blocked 258 (b), the user's "Open, I freeze
it"): does the data's span add anything to the sign? X19c's flip (arm t) undone by repulsive writes that all carry the
same energy on the calibration tokens: a projection on the data's top-k span, an isotropic shrink, random projections
drawn inside the span's orthogonal complement, and, as the planted effect, the removed part D itself; over four doses.

    METS_DATA=<main>/data HF_HOME=<main>/data/hf HF_HUB_OFFLINE=1 python -m trackC_writeup.x19cp run    # GPU; resumes
    METS_DATA=<main>/data python -m trackC_writeup.x19cp read                                          # no GPU

`run --known-only --out DIR` stops after the known answers, arm t and arm d (a smoke of the wiring: no arm the
reading uses is run).

Tier 1, unregistered, description. X19c's calibration set, PC centring and second moment are reused unchanged
(`x19c.calibration`); null draws are seeded per (step, k, j, layer, head).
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
from trackC_writeup import x19c

OUT = u1.DATA / "trackC" / "x19cp" / "2026-12-24"
STEPS = (1000, 4000)                 # 1000 scored, 4000 beside
SCORED_STEP = 1000
KS = (50, 10)                        # 50 scored, 10 beside
K_SCORED = 50
DOSES = (0.25, 0.5, 1.0, 2.0)        # λ: the energy an arm writes, in units of E‖D z‖²
ABOVE_AT = (0.5, 1.0, 2.0)           # "span adds": above the bar at all of these
PLANT_AT = (0.25, 0.5, 1.0)          # the gate's planted effect: above the bar at all of these
N_BAR, N_ANY = 20, 5                 # out-of-span draws that set a bar; pseudo-spans (anywhere), the planted null
ANY_MAX = 1                          # placed (design gate 5): at most this many pseudo-spans may read "span adds"
ENERGY_TOL, OUTSIDE_TOL = 1e-6, 1e-10        # placed (design known answers 2 and 3)
ADDS, NOMORE, MIXED = "span adds", "no more than the sign", "mixed"
NO_DAMAGE = x19c.NO_DAMAGE


class X19cpError(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for p in ("trackC_writeup/x19cp.py", "trackC_writeup/x19c.py", "trackC_writeup/c10_u3_run.py",
              "trackC_writeup/c10_u3.py", "trackS_subspace/s2.py"):
        h.update((REPO / p).read_bytes())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- per head (pure)

def complement(W: np.ndarray) -> np.ndarray:
    """An orthonormal basis of the orthogonal complement of col(W), W orthonormal (m × r)."""
    return np.linalg.svd(W, full_matrices=True)[0][:, W.shape[1]:]


def outside_proj(Wperp: np.ndarray, r: int, rng: np.random.Generator) -> np.ndarray:
    """A projection on a random r-dim subspace of col(Wperp)."""
    if Wperp.shape[1] < r:
        raise X19cpError(f"the complement has {Wperp.shape[1]} dimensions, fewer than the rank {r}")
    N = Wperp @ np.linalg.qr(rng.standard_normal((Wperp.shape[1], r)))[0]
    return N @ N.T


def dose_c(X: np.ndarray, S: np.ndarray, E0: float, lam: float) -> float:
    """c with E‖c X z‖² = λ E0."""
    if E0 <= 0:
        return 0.0
    eX = x19c.energy(X, S)
    if not eX > 0:
        raise X19cpError("a direction with no energy on the calibration tokens cannot be matched")
    return float(np.sqrt(lam * E0 / eX))


def parse(kind: str) -> Tuple[str, Optional[int], object, float]:
    """(family, k, j, λ) of an arm name: t, d, pl_λ, iso_λ, span{k}_λ, out{k}_{j}_λ, any{k}_{j}_λ,
    anyout{k}_{j}_{i}_λ (draw i inside pseudo-span j's complement; j is then the pair (j, i)), att_span{k}, att_iso."""
    if kind in ("t", "d"):
        return kind, None, None, 1.0
    if kind == "att_iso":
        return "att_iso", None, None, 1.0
    if kind.startswith("att_span"):
        return "att_span", int(kind[len("att_span"):]), None, 1.0
    head, *rest = kind.split("_")
    if head in ("pl", "iso"):
        return head, None, None, float(rest[0])
    if head.startswith("span"):
        return "span", int(head[4:]), None, float(rest[0])
    if head.startswith("anyout"):
        return "anyout", int(head[6:]), (int(rest[0]), int(rest[1])), float(rest[2])
    if head.startswith(("out", "any")):
        return head[:3], int(head[3:]), int(rest[0]), float(rest[1])
    raise X19cpError(f"unknown arm {kind}")


class Plan:
    """X19c's per-head plan (D, S, the span projections) plus the complements; ``core(kind, l, h)`` builds any arm."""

    def __init__(self, heads, cal: Dict, step: int):
        self.heads, self.step = heads, step
        self.base = x19c.Plan(heads, cal, step)
        self.arms, self.worst_proj = self.base.arms, self.base.worst_proj
        self.h = {}
        for l, h, f in heads.each():
            row = self.base.h[(l, h)]
            out = {"E0": x19c.energy(row["D"], row["S"])}
            for k in KS:
                W, r = x19c.ordered_basis(f["Q"].T @ cal["U"][l][:, :k])
                out[f"W{k}"], out[f"perp{k}"] = W, complement(W)
                if r != row[f"r{k}"]:
                    raise X19cpError(f"span rank at L{l}H{h} k{k}: {r} against {row[f'r{k}']}")
            self.h[(l, h)] = out

    def null_P(self, k: int, j: int, l: int, h: int) -> np.ndarray:
        rng = np.random.default_rng(seed_for("x19cp-null", self.step, k, j, l, h))
        return outside_proj(self.h[(l, h)][f"perp{k}"], self.base.h[(l, h)][f"r{k}"], rng)

    def any_P(self, k: int, j: int, l: int, h: int) -> np.ndarray:
        rng = np.random.default_rng(seed_for("x19cp-any", self.step, k, j, l, h))
        row = self.base.h[(l, h)]
        return x19c.rand_proj(row[f"P{k}"].shape[0], row[f"r{k}"], rng)

    def any_basis(self, k: int, j: int, l: int, h: int) -> np.ndarray:
        """An orthonormal basis of pseudo-span j."""
        return np.linalg.svd(self.any_P(k, j, l, h))[0][:, :self.base.h[(l, h)][f"r{k}"]]

    def anyout_P(self, k: int, j: int, i: int, l: int, h: int) -> np.ndarray:
        """Draw i of pseudo-span j's own bar: inside its complement, as ``null_P`` is inside the data span's."""
        rng = np.random.default_rng(seed_for("x19cp-anyout", self.step, k, j, i, l, h))
        return outside_proj(complement(self.any_basis(k, j, l, h)), self.base.h[(l, h)][f"r{k}"], rng)

    def direction(self, family: str, k: Optional[int], j, l: int, h: int) -> Tuple[np.ndarray, float]:
        """(X, sign): the arm is K′ + sign · c · X."""
        row = self.base.h[(l, h)]
        if family == "pl":
            return row["D"], 1.0
        if family == "iso":
            return np.eye(row["D"].shape[0]), -1.0
        if family == "att_iso":
            return np.eye(row["D"].shape[0]), 1.0
        if family == "span":
            return row[f"P{k}"], -1.0
        if family == "att_span":
            return row[f"P{k}"], 1.0
        if family == "out":
            return self.null_P(k, j, l, h), -1.0
        if family == "any":
            return self.any_P(k, j, l, h), -1.0
        if family == "anyout":
            return self.anyout_P(k, j[0], j[1], l, h), -1.0
        raise X19cpError(f"unknown family {family}")

    def core(self, kind: str, l: int, h: int) -> Tuple[np.ndarray, Dict[str, float]]:
        """The head's core under ``kind``, and its known answers: energy error (relative) and c."""
        K, Kp = self.heads.frames[l][h]["K"], self.arms[(l, h)]["Kp"]
        family, k, j, lam = parse(kind)
        if family == "t":
            return Kp, {"c": 0.0, "energy_err": 0.0, "outside_err": 0.0}
        row, E0 = self.base.h[(l, h)], self.h[(l, h)]["E0"]
        if family == "d":
            return Kp + row["D"], {"c": 1.0, "energy_err": 0.0, "outside_err": 0.0}
        X, sign = self.direction(family, k, j, l, h)
        c = dose_c(X, row["S"], E0, lam)
        err = abs(x19c.energy(c * X, row["S"]) - lam * E0) / E0 if E0 > 0 else 0.0
        out = 0.0
        if family == "out":
            W = self.h[(l, h)][f"W{k}"]
            out = float(np.linalg.norm(W.T @ X @ W))
        elif family == "anyout":
            W = self.any_basis(k, j[0], l, h)
            out = float(np.linalg.norm(W.T @ X @ W))
        return Kp + sign * c * X, {"c": c, "energy_err": float(err), "outside_err": out}

    def cores(self, kind: str, S_v1: Optional[Sequence[np.ndarray]] = None) -> Tuple[List[np.ndarray], Dict[str, float]]:
        """Per-layer (H, 2k, 2k) cores for ``kind`` on every head, and the worst known answers over heads. With V1's
        second moments (``S_v1``, per layer), also the arm's write energy there over its dose's share of D's there."""
        layers, cs, v1, e_err, o_err = [], [], [], 0.0, 0.0
        lam = parse(kind)[3]
        for l, row in enumerate(self.heads.frames):
            stack = []
            for h, f in enumerate(row):
                M, ka = self.core(kind, l, h)
                stack.append(M)
                cs.append(ka["c"])
                e_err, o_err = max(e_err, ka["energy_err"]), max(o_err, ka["outside_err"])
                if S_v1 is not None:
                    S = f["Q"].T @ S_v1[l] @ f["Q"]
                    ref = lam * x19c.energy(self.base.h[(l, h)]["D"], S)
                    if ref > 0:
                        v1.append(x19c.energy(M - self.arms[(l, h)]["Kp"], S) / ref)
            layers.append(np.stack(stack))
        out = {"energy_err": e_err, "outside_err": o_err, "c_median": float(np.median(cs)),
               "c_q90": float(np.quantile(cs, 0.9)), "c_max": float(np.max(cs))}
        if v1:
            out["v1_energy_over_dose_median"] = float(np.median(v1))
            out["v1_energy_over_dose_q90"] = float(np.quantile(v1, 0.9))
        return layers, out


def config_names() -> List[str]:
    out = ["t", "d"] + [f"pl_{x}" for x in DOSES] + [f"iso_{x}" for x in DOSES]
    for k in KS:
        out += [f"out{k}_{j}_{x}" for j in range(N_BAR) for x in DOSES]
        out += [f"any{k}_{j}_{x}" for j in range(N_ANY) for x in DOSES]
        out += [f"anyout{k}_{j}_{i}_{x}" for j in range(N_ANY) for i in range(N_BAR) for x in ABOVE_AT]
    out += [f"span{k}_{x}" for k in KS for x in DOSES]
    return out + [f"att_span{k}" for k in KS] + ["att_iso"]


# ---------------------------------------------------------------- the reading (pure)

def above(rho: Dict[str, float], series: str, k: int, lam: float, bar: Optional[str] = None) -> bool:
    """``series`` (an arm-name prefix) returns more than the isotropic arm and every draw of its bar at dose λ
    (``bar``, a prefix; the data span's out draws unless named)."""
    bar = bar or f"out{k}"
    return bool(rho[f"{series}_{lam}"] > max([rho[f"iso_{lam}"]] + [rho[f"{bar}_{j}_{lam}"] for j in range(N_BAR)]))


def label(rho: Dict[str, float], series: str, k: int, bar: Optional[str] = None) -> str:
    if not above(rho, series, k, 1.0, bar):
        return NOMORE
    return ADDS if all(above(rho, series, k, x, bar) for x in ABOVE_AT) else MIXED


def margin(rho: Dict[str, float], series: str, bar: str) -> float:
    """ρ of ``series`` at λ = 1 less the best draw of its bar (beside)."""
    return float(rho[f"{series}_1.0"] - max(rho[f"{bar}_{j}_1.0"] for j in range(N_BAR)))


def gate(rho: Dict[str, float], k: int) -> Dict:
    """The planted effect (the D-direction arm) must be above the data span's bar at PLANT_AT; the planted null: at
    most ANY_MAX of the N_ANY pseudo-spans, each against draws inside its own complement, may read "span adds"."""
    plant = {str(x): above(rho, "pl", k, x) for x in PLANT_AT}
    nulls = [label(rho, f"any{k}_{j}", k, f"anyout{k}_{j}") for j in range(N_ANY)]
    n = sum(v == ADDS for v in nulls)
    return {"planted_above": plant, "any_labels": nulls, "any_adds": int(n),
            "pass": bool(all(plant.values()) and n <= ANY_MAX)}


def read_cell(x: Dict[str, float], x_base: float, k: int, kind: str) -> Dict:
    """One step's readout (``x``: arm → value), one rank: ρ per arm, the gate, the label, and the best ρ per family."""
    x_t = x["t"]
    if not x19c.damaged(x_t, x_base, kind):
        return {"label": NO_DAMAGE, "base": x_base, "t": x_t}
    rho = {a: x19c.rho(x_t, v, x_base) for a, v in x.items()}
    g = gate(rho, k)
    lab = label(rho, f"span{k}", k)
    outs = {x_: [rho[f"out{k}_{j}_{x_}"] for j in range(N_BAR)] for x_ in DOSES}
    table = {str(d): {"span": rho[f"span{k}_{d}"], "iso": rho[f"iso_{d}"], "planted": rho[f"pl_{d}"],
                      "out_min": float(min(outs[d])), "out_median": float(np.median(outs[d])),
                      "out_max": float(max(outs[d])),
                      "any_min": float(min(rho[f"any{k}_{j}_{d}"] for j in range(N_ANY))),
                      "any_max": float(max(rho[f"any{k}_{j}_{d}"] for j in range(N_ANY)))} for d in DOSES}
    best = {"span": max(rho[f"span{k}_{d}"] for d in DOSES), "iso": max(rho[f"iso_{d}"] for d in DOSES),
            "out_max": max(rho[f"out{k}_{j}_{d}"] for j in range(N_BAR) for d in DOSES),
            "planted": max(rho[f"pl_{d}"] for d in DOSES)}
    return {"label": lab if g["pass"] else f"refused: the gate did not pass ({lab} as computed)",
            "label_computed": lab, "gate": g,
            "margin_at_1": {"span": margin(rho, f"span{k}", f"out{k}"),
                            "pseudo": [margin(rho, f"any{k}_{j}", f"anyout{k}_{j}") for j in range(N_ANY)]}, "base": x_base, "t": x_t, "doses": table, "best_over_doses": best,
            "att_span": rho[f"att_span{k}"], "att_iso": rho["att_iso"], "d": rho["d"]}


# ---------------------------------------------------------------- the pass (GPU)

def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12]


def v1_moments(model, inp, heads) -> List[np.ndarray]:
    """Per layer E[x̂ x̂ᵀ] over V1's tokens (positions ≥ T_FROM) of the unhooked model: beside, for each arm's energy."""
    import torch
    L = len(heads.layers)
    S, n = [0.0] * L, 0
    with torch.no_grad():
        for ids in inp.v1.values():
            o = model(ids, output_hidden_states=True)
            for l, lay in enumerate(heads.layers):
                x = o.hidden_states[l][0, x19c.T_FROM:].double()
                mu = x.mean(-1, keepdim=True)
                var = ((x - mu) ** 2).mean(-1, keepdim=True)
                xh = (x - mu) / torch.sqrt(var + lay.input_layernorm.eps)
                S[l] = S[l] + (xh.T @ xh).cpu().numpy()
            n += int(ids.shape[1]) - x19c.T_FROM
            del o
    return [s / n for s in S]


def input_digest(model, inp) -> Dict[str, str]:
    """What the arms were computed from, by content: the calibration texts, V1's token ids and the checkpoint."""
    from core.config import PROMPTS
    return {"cal_texts": _sha([PROMPTS[p] for p in x19c.CAL]),
            "v1_ids": _sha({p: ids.cpu().tolist() for p, ids in inp.v1.items()}),
            "revision": str(getattr(model.config, "_commit_hash", None))}


def run_step(step: int, out: Path, known_only: bool = False, device: str = "cuda") -> None:
    import torch
    from trackS_subspace import s2
    path = out / f"x19cp_{step}.json"
    rec = s2._resume(path, {"code": code_sha(), "step": step, "configs": {}, "known": {}, "beside": {}, "arms": {}})
    if rec.get("done") or x19c.refusal(rec) is not None:
        print(f"step {step}: {'done' if rec.get('done') else 'refused'} already", flush=True)
        return
    model, tok = s2.load(step)
    heads = s2.Heads(model)
    inp = s2.Inputs(tok, device)
    hook = None
    try:
        t0 = time.time()
        inputs = input_digest(model, inp)
        if rec.get("inputs", inputs) != inputs:
            raise X19cpError(f"{path} was made from other inputs ({rec['inputs']} against {inputs}); not resuming")
        rec["inputs"] = inputs
        S_v1 = v1_moments(model, inp, heads)
        cal = x19c.calibration(model, tok, heads)
        rec["beside"]["cal"] = {"prompts": list(x19c.CAL), "n_tokens": cal["n_tokens"], "N": cal["N"]}
        plan = Plan(heads, cal, step)
        ka = u3.arm_known_answers(plan.arms)
        u3._known(rec, "arm", ka, "(iii)", str(ka))
        u3._known(rec, "proj", {"err_max": plan.worst_proj, "pass": plan.worst_proj <= x19c.PROJ_TOL}, "3",
                  f"{plan.worst_proj:.2e}")
        if "wiring" not in rec["known"]:
            rec["known"]["wiring"] = u3.wiring_base(model, inp, heads)
            s2._save(path, rec)
        u3._known(rec, "wiring", rec["known"]["wiring"], "(i)", f"worst {rec['known']['wiring']['worst']:.2e}")
        hook = s2.Hook(model, heads)
        ps = s2._Pass(path, rec, model, inp, hook, t0)
        vb = rec["configs"]["base"]["V"]
        u3._known(rec, "base_v", {"V": vb, "panel": u3.PANEL_V[step], "pass": vb == u3.PANEL_V[step]}, "(ii)",
                  f"base V {vb}, panel {u3.PANEL_V[step]}")
        for kind in ("t", f"span{K_SCORED}_1.0"):
            cores, _ = plan.cores(kind)
            hook.set(cores)
            rb = readback_max(hook, heads, plan, kind, step)
            u3._known(rec, f"readback_{kind}", {"err_max": rb, "pass": rb <= s2.READBACK_TOL}, "(v)",
                      f"{kind} {rb:.2e}")
        if "d_logits" not in rec["known"]:
            hook.set(heads.cores("base")[0])
            lb = x19c.logits_v1(model, inp)
            hook.set(plan.cores("d")[0])
            ld = x19c.logits_v1(model, inp)
            err = max(s2.rel_err(ld[p], lb[p]) for p in lb)
            rec["known"]["d_logits"] = {"err_max": err, "tol": x19c.D_TOL, "pass": bool(err <= x19c.D_TOL)}
            del lb, ld
        u3._known(rec, "d_logits", rec["known"]["d_logits"], "2", f"{rec['known']['d_logits']['err_max']:.2e}")
        s2._save(path, rec)
        names = ["t", "d"] if known_only else config_names()
        for name in names:
            if ps.has(name):
                continue
            cores, a = plan.cores(name, S_v1)
            bad = a["energy_err"] > ENERGY_TOL or a["outside_err"] > OUTSIDE_TOL
            rec["arms"][name] = a
            if bad:
                u3._known(rec, f"arm_{name}", dict(a, **{"pass": False}), "2/3 (energy, outside)", f"{name} {a}")
            ps.run(name, cores)
        if not known_only:
            rec["done"] = True
        s2._save(path, rec)
        print(f"step {step}: {'known answers only' if known_only else 'done'}, {len(rec['configs'])} configs "
              f"({time.time() - t0:.0f}s)", flush=True)
    except u3.U3Refusal as e:
        s2._save(path, rec)
        print(f"step {step}: refused, {e}", flush=True)
    finally:
        if hook is not None:
            hook.close()
        del model, heads, inp, hook
        gc.collect()
        torch.cuda.empty_cache()


def readback_max(hook, heads, plan: Plan, kind: str, step: int) -> float:
    from trackS_subspace import s2
    rng = np.random.default_rng(seed_for("x19cp-readback", step, kind))
    picks = rng.choice(len(plan.arms), u3.N_READBACK, replace=False)
    errs = []
    for p in picks:
        l, h = divmod(int(p), heads.H)
        f = heads.frames[l][h]
        errs.append(float(np.linalg.norm(s2.readback(hook, l, h) - f["Q"] @ plan.core(kind, l, h)[0] @ f["Q"].T)
                          / np.linalg.norm(f["K"])))
    return max(errs)


# ---------------------------------------------------------------- the reading (no GPU)

def refusal(rec: Dict) -> Optional[str]:
    for k, v in rec.get("known", {}).items():
        if not v["pass"]:
            return f"known answer failed ({k})"
    return None


def read(out: Path) -> Dict:
    from core.record_load import load_record, sha256_file
    from core.records import write_record
    res = {"code": code_sha(), "design": "trackC_writeup/design-X19cp.md (frozen 2026-12-24)", "records": {},
           "steps": {}}
    for step in STEPS:
        p = out / f"x19cp_{step}.json"
        if not p.exists():
            raise X19cpError(f"{p} missing")
        rec = load_record(p, expect={"code": res["code"], "step": step})    # other code's record is refused
        res["records"][p.name] = sha256_file(p)[:12]
        why = refusal(rec)
        if why is not None:
            res["steps"][str(step)] = {"refused": why}
            continue
        if not rec.get("done"):
            raise X19cpError(f"{p} not done")
        c = rec["configs"]
        missing = [n for n in config_names() if n not in c]
        if missing:
            raise X19cpError(f"{p}: {len(missing)} arms missing, first {missing[:3]}")
        v1 = lambda n: rec["arms"].get(n, {}).get("v1_energy_over_dose_median")           # noqa: E731
        ratio = {str(k): float(np.median([v1(f"out{k}_{j}_1.0") for j in range(N_BAR)]) / v1(f"span{k}_1.0"))
                 for k in KS if v1(f"span{k}_1.0")}
        st = {"scored": step == SCORED_STEP, "known": rec["known"], "cal": rec["beside"]["cal"],
              "arms": rec["arms"], "cells": {}, "v1_energy_out_over_span": ratio}
        for kind in ("nll", "G"):
            x = {n: x19c._x(c[n], kind) for n in config_names()}
            st["cells"][kind] = {str(k): read_cell(x, x19c._x(c["base"], kind), k, kind) for k in KS}
        res["steps"][str(step)] = st
    s = res["steps"].get(str(SCORED_STEP), {})
    res["outcome"] = s["cells"]["nll"][str(K_SCORED)]["label"] if "cells" in s else f"refused: {s.get('refused')}"
    res["rho_span"] = [cell["doses"]["1.0"]["span"] for st in res["steps"].values() if "cells" in st
                       for by_k in st["cells"].values() for cell in by_k.values() if "doses" in cell]
    write_record(out / "readings.json", res, require=["rho_span"] if res["rho_span"] else ["outcome"])
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--steps", type=int, nargs="*", default=list(STEPS))
    ap.add_argument("--known-only", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if a.known_only and a.out == OUT:
            ap.error("--known-only writes a partial record: give it an --out of its own")
        a.out.mkdir(parents=True, exist_ok=True)
        for s in a.steps:
            run_step(s, a.out, a.known_only, a.device)
        return 0
    r = read(a.out)
    print("outcome (1000, NLL, k = 50):", r["outcome"])
    for s, st in r["steps"].items():
        if "refused" in st:
            print(f"{s}: refused ({st['refused']})")
            continue
        for kind, by_k in st["cells"].items():
            for k, cell in by_k.items():
                print(f"{s} {kind} k={k}: {cell['label']}")
                if "doses" not in cell:
                    continue
                g = cell["gate"]
                print(f"    gate {g['pass']}: planted above {g['planted_above']}, pseudo-spans 'span adds' "
                      f"{g['any_adds']}/{N_ANY}; d {cell['d']:+.3f}, att span {cell['att_span']:+.3f}, att iso "
                      f"{cell['att_iso']:+.3f}")
                m = cell["margin_at_1"]
                print(f"    margin over own bar at λ 1: span {m['span']:+.3f}, pseudo-spans "
                      f"{[round(x, 3) for x in m['pseudo']]}; V1 energy out/span "
                      f"{st['v1_energy_out_over_span'].get(k)}")
                for d, t in cell["doses"].items():
                    print(f"    λ {d:>4}: span {t['span']:+.3f}  iso {t['iso']:+.3f}  outside "
                          f"[{t['out_min']:+.3f}, {t['out_median']:+.3f}, {t['out_max']:+.3f}]  anywhere "
                          f"[{t['any_min']:+.3f}, {t['any_max']:+.3f}]  planted {t['planted']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
