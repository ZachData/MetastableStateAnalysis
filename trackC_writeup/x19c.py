"""
trackC_writeup/x19c.py — X19c, frozen 2026-12-20 16:15 by the user (Blocked 254: D1 (a), D2 (c), D3 (a), D4 (a),
D5 (c), D6 as written; `design-X19c.md`): undo the OV turn by replacement, not deletion. On pythia-410m seed 0, per
edited head in S2's core coordinates: arm t is U3's flip (`c10_u3.arm_t_eig`), D = K − K′ what it removes, and arm r
writes the flip plus a repulsive projection on the layer's value-input span, K′ − c P, c energy-matched to D on a
calibration set disjoint from v1. ρ_X = (X_t − X_arm) / (X_t − X_base) on v1's NLL and on G.

    METS_DATA=<main>/data HF_HOME=<main>/data/hf HF_HUB_OFFLINE=1 python -m trackC_writeup.x19c run    # GPU; resumes
    METS_DATA=<main>/data python -m trackC_writeup.x19c read                                          # no GPU
    METS_DATA=… HF_HOME=… python -m trackC_writeup.x19c beside    # GPU, post hoc: the nulls' energy on the data

Placed here, before any output (the design leaves them open): the calibration set is the 12 library prompts outside
v1 (`CAL`; `short_heterogeneous` and `repeated_tokens` left out, too short and degenerate), each truncated at 512 tokens
as v1 is, positions t ≥ 16 (as X19a); the span is the top-k eigenvectors of the pooled tokens' centred covariance of
x̂, the LN output without γ, β that the hook's cores act on; E‖Mz‖² uses the uncentred second moment (the hook acts on
x̂ itself); QᵀU is re-orthonormalised by QR in PC order (D3 (b)'s fade weights its columns); a null P_j is the
projection on a Gaussian span of the same rank in Q's 2k coordinates, drawn per (step, k, j, layer, head).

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

from trackB_circuit.b2a import REPO, seed_for
from trackC_writeup import c10_u1 as u1
from trackC_writeup import c10_u3_run as u3

OUT = u1.DATA / "trackC" / "x19c" / "2026-12-21"
U3_DIR = u1.DATA / "trackC" / "c10" / "2026-12-15-u3"
STEPS = (1000, 4000)                 # D5: 1000 scored, 4000 beside
SCORED_STEP = 1000
LAYERS_B = (7, 8, 9, 10, 11, 12)     # D5 (b): U4's layers, one at a time, scored on G
KS = (50, 10)                        # D2 (c): 50 scored, 10 beside
K_SCORED = 50
N_NULL = 20
NULL_PASS = 19                       # the gate's planted null: "not replaced" on 19 of 20
FADE = (1.0, 0.9, 0.79, 0.67, 0.60)  # D3 (b), over bands of ten PCs (X19a⁗), beside
BAR_HI, BAR_LO = 0.8, 0.2            # D6
PROJ_TOL = 1e-6                      # placed (design: known answer 3)
D_TOL = 1e-4                         # placed (design: known answer 2): arm d's logits against base's, relative
RANK_TOL = 1e-8                      # placed: numerical rank of QᵀU, relative to its largest singular value
T_FROM = 16
MAX_TOKENS = 512
CAL = ("wiki_photosynthesis", "wiki_byzantium", "lincoln_letter_short", "lincoln_letter_long", "paper_attention",
       "paper_svflow", "quijote_capitulo", "moby_loomings", "sklearn_kmeans_code", "scipy_linkage_code",
       "latex_beamer", "latex_article")
REPLACED, PARTLY, NOT, NO_DAMAGE = "replaced", "partly replaced", "not replaced", "refused: no damage to replace"


class X19cError(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for p in ("trackC_writeup/x19c.py", "trackC_writeup/c10_u3_run.py", "trackC_writeup/c10_u3.py",
              "trackS_subspace/s2.py"):
        h.update((REPO / p).read_bytes())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- the projections and strengths (pure)

def ordered_basis(A: np.ndarray) -> Tuple[np.ndarray, int]:
    """An orthonormal basis of col(A), column order kept (QR) when A has full column rank; else the top-r left
    singular vectors. Returns (W, r)."""
    s = np.linalg.svd(A, compute_uv=False)
    r = int(np.sum(s > RANK_TOL * s[0])) if s.size and s[0] > 0 else 0
    if r == A.shape[1]:
        return np.linalg.qr(A)[0], r
    return np.linalg.svd(A, full_matrices=False)[0][:, :r], r


def fade_weights(k: int) -> np.ndarray:
    return np.repeat(np.asarray(FADE, float), 10)[:k]


def span_proj(Q: np.ndarray, U: np.ndarray, w: Optional[np.ndarray] = None) -> Tuple[np.ndarray, int]:
    """P = W diag(w) Wᵀ in Q's coordinates, W the re-orthonormalised QᵀU (w = 1: a projection). Returns (P, rank)."""
    W, r = ordered_basis(Q.T @ U)
    if w is None:
        return W @ W.T, r
    if r != U.shape[1]:
        raise X19cError(f"a weighted span needs full rank (rank {r} of {U.shape[1]})")
    return (W * w) @ W.T, r


def rand_proj(m: int, r: int, rng: np.random.Generator) -> np.ndarray:
    W = np.linalg.qr(rng.standard_normal((m, r)))[0]
    return W @ W.T


def proj_err(P: np.ndarray, r: int) -> float:
    """Known answer 3: max(‖P² − P‖_F, |tr P − r|)."""
    return float(max(np.linalg.norm(P @ P - P), abs(np.trace(P) - r)))


def energy(M: np.ndarray, S: np.ndarray) -> float:
    """E‖M z‖² = tr(M S Mᵀ), S = E[z zᵀ]."""
    return float(np.trace(M @ S @ M.T))


def c_energy(D: np.ndarray, P: np.ndarray, S: np.ndarray) -> float:
    """D4 (a): c with E‖c P z‖² = E‖D z‖²."""
    eP = energy(P, S)
    return float(np.sqrt(max(energy(D, S), 0.0) / eP)) if eP > 0 else 0.0


def c_ls(D: np.ndarray, P: np.ndarray, S: np.ndarray) -> float:
    """D4 (b): the c minimising E‖(D + c P) z‖², so that K′ − c P is nearest K: c = −tr(D S Pᵀ) / tr(P S Pᵀ)."""
    eP = energy(P, S)
    return float(-np.trace(D @ S @ P.T) / eP) if eP > 0 else 0.0


def align(D: np.ndarray, P: np.ndarray, S: np.ndarray) -> float:
    """Beside: the cosine of D with −P in the tokens' metric (1: D is a negative multiple of P on the data)."""
    den = np.sqrt(energy(D, S) * energy(P, S))
    return float(-np.trace(D @ S @ P.T) / den) if den > 0 else 0.0


# ---------------------------------------------------------------- the reading (pure)

def rho(x_t: float, x_arm: float, x_base: float) -> float:
    return float((x_t - x_arm) / (x_t - x_base))


def damaged(x_t: float, x_base: float, kind: str) -> bool:
    """The flip damaged the readout: NLL rose (kind ``nll``) or G fell (kind ``G``)."""
    return bool(x_t > x_base) if kind == "nll" else bool(x_t < x_base)


def beats_all(x: float, others: Sequence[float], kind: str) -> bool:
    """D6's "below all nulls" on NLL; on G (copying, where the flip lowers it) the same side is "above all"."""
    o = np.asarray(others, float)
    return bool(x < o.min()) if kind == "nll" else bool(x > o.max())


def read_label(x_base: float, x_t: float, x_arm: float, x_nulls: Sequence[float], kind: str) -> Dict:
    """D6: replaced (ρ ≥ 0.8 and beyond every null), partly (0.2 ≤ ρ < 0.8 and beyond every null), else not."""
    if not damaged(x_t, x_base, kind):
        return {"label": NO_DAMAGE, "rho": None}
    r = rho(x_t, x_arm, x_base)
    b = beats_all(x_arm, x_nulls, kind)
    lab = REPLACED if (r >= BAR_HI and b) else PARTLY if (BAR_LO <= r < BAR_HI and b) else NOT
    rn = [rho(x_t, x, x_base) for x in x_nulls]
    return {"label": lab, "rho": r, "beyond_all_nulls": b, "null_rho": {"min": float(min(rn)),
            "median": float(np.median(rn)), "max": float(max(rn))}}


def gate_read(x_base: float, x_t: float, x_d: float, x_half: float, x_nulls: Sequence[float], kind: str) -> Dict:
    """Known answer 4: the planted effect K′ + D must read "replaced", K′ + ½D must not read "not replaced"; the planted
    null, each n_j read against the other 19, must read "not replaced" on NULL_PASS of N_NULL. (At most one draw can
    be beyond the other 19, so the null half passes by construction unless draws tie; recorded, not hidden.)"""
    eff = read_label(x_base, x_t, x_d, x_nulls, kind)
    half = read_label(x_base, x_t, x_half, x_nulls, kind)
    x = list(x_nulls)
    nl = [read_label(x_base, x_t, x[j], x[:j] + x[j + 1:], kind)["label"] for j in range(len(x))]
    n_not = sum(v == NOT for v in nl)
    ok = eff["label"] == REPLACED and half["label"] not in (NOT, NO_DAMAGE) and n_not >= NULL_PASS
    return {"effect": eff, "half": half, "null_not": int(n_not), "null_of": len(x), "pass": bool(ok)}


# ---------------------------------------------------------------- per head (CPU)

class Plan:
    """One step's heads: arm t, D, the spans' projections, and the strengths, per head; ``cores(name)`` builds any
    configuration's per-layer cores (nulls drawn on the fly, from fixed seeds)."""

    def __init__(self, heads, cal: Dict, step: int):
        self.heads, self.step, self.cal = heads, step, cal
        self.arms = {(l, h): u3.arm_head(f) for l, h, f in heads.each()}
        self.h = {}
        worst_proj = 0.0
        for l, h, f in heads.each():
            Kp = self.arms[(l, h)]["Kp"]
            D = f["K"] - Kp
            S = f["Q"].T @ cal["S"][l] @ f["Q"]
            row = {"D": D, "S": S}
            for k in KS:
                P, r = span_proj(f["Q"], cal["U"][l][:, :k])
                worst_proj = max(worst_proj, proj_err(P, r))
                row[f"P{k}"], row[f"r{k}"], row[f"c{k}"] = P, r, c_energy(D, P, S)
                row[f"ls{k}"], row[f"al{k}"] = c_ls(D, P, S), align(D, P, S)
            Pf, _ = span_proj(f["Q"], cal["U"][l][:, :K_SCORED], fade_weights(K_SCORED))
            row["Pf"], row["cf"] = Pf, c_energy(D, Pf, S)
            self.h[(l, h)] = row
        self.worst_proj = worst_proj

    def null_P(self, k: int, j: int, l: int, h: int) -> np.ndarray:
        row = self.h[(l, h)]
        P = rand_proj(row[f"P{k}"].shape[0], row[f"r{k}"], np.random.default_rng(seed_for("x19c-null", self.step, k, j, l, h)))
        e = proj_err(P, row[f"r{k}"])
        if e > PROJ_TOL:
            raise X19cError(f"null projection at L{l}H{h} k{k} j{j}: {e:.2e} (known answer 3)")
        return P

    def core(self, kind: str, l: int, h: int) -> np.ndarray:
        """``kind``: t, d, half, r{k}, rp{k}, n{k}_{j}, r50_fade, r50_ls."""
        K, Kp, row = self.heads.frames[l][h]["K"], self.arms[(l, h)]["Kp"], self.h[(l, h)]
        if kind == "t":
            return Kp
        if kind == "d":
            return Kp + row["D"]
        if kind == "half":
            return Kp + 0.5 * row["D"]
        if kind == "r50_fade":
            return Kp - row["cf"] * row["Pf"]
        if kind == "r50_ls":
            return Kp - row["ls50"] * row["P50"]
        if kind.startswith("rp"):
            k = int(kind[2:])
            return Kp + row[f"c{k}"] * row[f"P{k}"]
        if kind.startswith("r"):
            k = int(kind[1:])
            return Kp - row[f"c{k}"] * row[f"P{k}"]
        if kind.startswith("n"):
            k, j = (int(x) for x in kind[1:].split("_"))
            return Kp - row[f"c{k}"] * self.null_P(k, j, l, h)
        raise X19cError(f"unknown arm {kind}")

    def cores(self, kind: str, layers: Optional[Sequence[int]] = None) -> List[np.ndarray]:
        """Per-layer (H, 2k, 2k) cores: ``kind`` on every head of ``layers`` (None: all), base elsewhere."""
        out = []
        for l, row in enumerate(self.heads.frames):
            edit = layers is None or l in layers
            out.append(np.stack([self.core(kind, l, h) if edit else f["K"].copy() for h, f in enumerate(row)]))
        return out

    def summary(self) -> Dict:
        q = lambda x: {"median": float(np.median(x)), "q10": float(np.quantile(x, 0.1)),        # noqa: E731
                       "q90": float(np.quantile(x, 0.9)), "min": float(np.min(x)), "max": float(np.max(x))}
        rows = [r for r in self.h.values() if np.linalg.norm(r["D"]) > 0]
        out = {"n_heads": len(self.h), "n_edited": len(rows), "proj_err_max": self.worst_proj}
        for k in KS:
            out[f"k{k}"] = {"rank_min": int(min(r[f"r{k}"] for r in self.h.values())),
                            "c": q([r[f"c{k}"] for r in rows]), "c_ls": q([r[f"ls{k}"] for r in rows]),
                            "align": q([r[f"al{k}"] for r in rows]),
                            "ls_over_energy": q([r[f"ls{k}"] / r[f"c{k}"] for r in rows if r[f"c{k}"] > 0])}
        out["fade_c_over_uniform"] = q([r["cf"] / r["c50"] for r in rows if r["c50"] > 0])
        return out


# ---------------------------------------------------------------- the pass (GPU)

def calibration(model, tok, heads) -> Dict:
    """Per layer: the top-50 principal directions of x̂ (the LN output without γ, β) over the calibration tokens, their
    variance shares, and the uncentred second moment S = E[x̂ x̂ᵀ] (d × d, float64). Unhooked model."""
    import torch
    from core.config import PROMPTS
    from trackA_force.a1a import V1
    if set(CAL) & set(V1):
        raise X19cError("the calibration set overlaps v1")
    L = len(heads.layers)
    xs: List[List[np.ndarray]] = [[] for _ in range(L)]
    n_tok = {}
    with torch.no_grad():
        for p in CAL:
            enc = tok(PROMPTS[p], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
            ids = enc["input_ids"].to(next(model.parameters()).device)
            o = model(ids, output_hidden_states=True)
            n_tok[p] = int(ids.shape[1])
            for l, lay in enumerate(heads.layers):
                x = o.hidden_states[l][0, T_FROM:].double()
                mu = x.mean(-1, keepdim=True)
                var = ((x - mu) ** 2).mean(-1, keepdim=True)
                xs[l].append(((x - mu) / torch.sqrt(var + lay.input_layernorm.eps)).cpu().numpy())
            del o
    U, share, S = [], [], []
    for l in range(L):
        X = np.concatenate(xs[l], 0)
        xs[l] = []
        C = X - X.mean(0)
        w, V = np.linalg.eigh(C.T @ C / len(X))
        order = np.argsort(w)[::-1]
        U.append(V[:, order[:max(KS)]])
        share.append((w[order[:max(KS)]] / w.sum()).tolist())
        S.append(X.T @ X / len(X))
    return {"U": U, "S": S, "share": share, "n_tokens": n_tok, "N": int(sum(n - T_FROM for n in n_tok.values()))}


def logits_v1(model, inp) -> Dict[str, object]:
    import torch
    with torch.no_grad():
        return {p: model(ids, output_attentions=True).logits.float().cpu() for p, ids in inp.v1.items()}


def config_names() -> List[Tuple[str, str, Optional[Tuple[int, ...]]]]:
    """(record name, arm kind, layers edited or None) in run order: (a) all heads first, then (b) layer by layer."""
    a = ["t", "d", "half", "r50", "rp50"] + [f"n50_{j}" for j in range(N_NULL)] + ["r10", "rp10"] \
        + [f"n10_{j}" for j in range(N_NULL)] + ["r50_fade", "r50_ls"]
    b = ["t", "d", "half", "r50", "rp50"] + [f"n50_{j}" for j in range(N_NULL)] + ["r10", "rp10"] \
        + [f"n10_{j}" for j in range(N_NULL)]
    out = [(f"A_{k}", k, None) for k in a]
    for L in LAYERS_B:
        out += [(f"L{L}_{k}", k, (L,)) for k in b]
    return out


def readback_max(hook, heads, plan: Plan, kind: str, step: int) -> float:
    from trackS_subspace import s2
    rng = np.random.default_rng(seed_for("x19c-readback", step, kind))
    picks = rng.choice(len(plan.arms), u3.N_READBACK, replace=False)
    errs = []
    for p in picks:
        l, h = divmod(int(p), heads.H)
        f = heads.frames[l][h]
        errs.append(float(np.linalg.norm(s2.readback(hook, l, h) - f["Q"] @ plan.core(kind, l, h) @ f["Q"].T)
                          / np.linalg.norm(f["K"])))
    return max(errs)


def run_step(step: int, out: Path) -> None:
    import torch
    from trackS_subspace import s2
    path = out / f"x19c_{step}.json"
    rec = s2._resume(path, {"code": code_sha(), "step": step, "configs": {}, "known": {}, "beside": {}})
    if rec.get("done") or u3.refusal(rec) is not None:
        print(f"step {step}: {'done' if rec.get('done') else 'refused'} already", flush=True)
        return
    model, tok = s2.load(step)
    heads = s2.Heads(model)
    inp = s2.Inputs(tok, "cuda")
    hook = None
    try:
        t0 = time.time()
        cal = calibration(model, tok, heads)
        rec["beside"]["cal"] = {"prompts": list(CAL), "n_tokens": cal["n_tokens"], "N": cal["N"],
                                "share_top50_median_over_layers": float(np.median([sum(s) for s in cal["share"]])),
                                "share_top10_median_over_layers": float(np.median([sum(s[:10]) for s in cal["share"]]))}
        plan = Plan(heads, cal, step)
        rec["beside"]["plan"] = plan.summary()
        print(f"step {step}: calibration {cal['N']} tokens, plan {json.dumps(rec['beside']['plan'])} "
              f"({time.time() - t0:.0f}s)", flush=True)
        ka = u3.arm_known_answers(plan.arms)
        u3._known(rec, "arm", ka, "(iii)", str(ka))
        u3._known(rec, "proj", {"err_max": plan.worst_proj, "pass": plan.worst_proj <= PROJ_TOL}, "3",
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
        for kind in ("t", "r50"):
            hook.set(plan.cores(kind))
            rb = readback_max(hook, heads, plan, kind, step)
            u3._known(rec, f"readback_{kind}", {"err_max": rb, "pass": rb <= s2.READBACK_TOL}, "(v)", f"{kind} {rb:.2e}")
        if "d_logits" not in rec["known"]:
            hook.set(heads.cores("base")[0])
            lb = logits_v1(model, inp)
            hook.set(plan.cores("d"))
            ld = logits_v1(model, inp)
            err = max(s2.rel_err(ld[p], lb[p]) for p in lb)
            rec["known"]["d_logits"] = {"err_max": err, "tol": D_TOL, "pass": bool(err <= D_TOL)}
            del lb, ld
        u3._known(rec, "d_logits", rec["known"]["d_logits"], "2", f"{rec['known']['d_logits']['err_max']:.2e}")
        s2._save(path, rec)
        for name, kind, layers in config_names():
            if ps.has(name):
                continue
            ps.run(name, plan.cores(kind, layers))          # saved by the pass (no name of ours is a control's)
        rec["done"] = True
        s2._save(path, rec)
        print(f"step {step}: done, {len(rec['configs'])} configs ({time.time() - t0:.0f}s)", flush=True)
    except u3.U3Refusal as e:
        s2._save(path, rec)
        print(f"step {step}: refused, {e}", flush=True)
    finally:
        if hook is not None:
            hook.close()
        del model, heads, inp, hook
        gc.collect()
        torch.cuda.empty_cache()


KNOWN = (("arm", "(iii)"), ("proj", "3"), ("wiring", "(i)"), ("base_v", "(ii)"), ("readback_t", "(v)"),
         ("readback_r50", "(v)"), ("d_logits", "2"))


def refusal(rec: Dict) -> Optional[str]:
    for k, name in KNOWN:
        if k in rec.get("known", {}) and not rec["known"][k]["pass"]:
            return f"known answer {name} failed ({k})"
    return None


# ---------------------------------------------------------------- the reading (no GPU)

def _nll(cfg: Dict) -> float:
    return float(np.mean(list(cfg["nll"].values())))


def _x(cfg: Dict, kind: str) -> float:
    return _nll(cfg) if kind == "nll" else float(cfg["G"])


def read_part(c: Dict, prefix: str, kind: str, extra: Sequence[str] = ()) -> Dict:
    """One part ((a) "A_", or (b) "L{L}_") on one readout: the gate, the k = 50 cell (and k = 10 beside), r⁺, the
    beside arms ρ, and the other readout's ρ beside."""
    xb = _x(c["base"], kind)
    xt = _x(c[f"{prefix}t"], kind)
    nul = {k: [_x(c[f"{prefix}n{k}_{j}"], kind) for j in range(N_NULL)] for k in KS}
    out = {"kind": kind, "base": xb, "t": xt, "damage": xt - xb,
           "gate": gate_read(xb, xt, _x(c[f"{prefix}d"], kind), _x(c[f"{prefix}half"], kind), nul[K_SCORED], kind)}
    for k in KS:
        out[f"k{k}"] = read_label(xb, xt, _x(c[f"{prefix}r{k}"], kind), nul[k], kind)
        out[f"k{k}"]["r_plus"] = read_label(xb, xt, _x(c[f"{prefix}rp{k}"], kind), nul[k], kind)
    for e in extra:
        out[e] = read_label(xb, xt, _x(c[f"{prefix}{e}"], kind), nul[K_SCORED], kind)
    # beside (added 2026-12-21 after the read): the same gate against k = 10's own nulls, for the k = 10 cell
    out["gate_k10"] = gate_read(xb, xt, _x(c[f"{prefix}d"], kind), _x(c[f"{prefix}half"], kind), nul[10], kind)
    if not out["gate"]["pass"]:
        out["k50"]["label_as_frozen"] = out["k50"]["label"]
        out["k50"]["label"] = f"refused: the gate did not pass ({out['k50']['label']} as computed)"
    return out


def read(out: Path) -> Dict:
    from core.records import write_record
    res = {"code": code_sha(), "design": "trackC_writeup/design-X19c.md (frozen 2026-12-20 16:15)", "records": {},
           "steps": {}}
    for step in STEPS:
        p = out / f"x19c_{step}.json"
        if not p.exists():
            raise X19cError(f"{p} missing")
        body = p.read_bytes()
        res["records"][p.name] = hashlib.sha256(body).hexdigest()[:12]
        rec = json.loads(body)
        why = refusal(rec)
        if why is not None:
            res["steps"][str(step)] = {"refused": why}
            continue
        if not rec.get("done"):
            raise X19cError(f"{p} not done")
        c = rec["configs"]
        st = {"scored": step == SCORED_STEP, "known": rec["known"], "plan": rec["beside"]["plan"],
              "cal": rec["beside"]["cal"],
              "A": {"nll": read_part(c, "A_", "nll", ("r50_fade", "r50_ls")),
                    "G": read_part(c, "A_", "G", ("r50_fade", "r50_ls"))},
              "B": {}}
        u3p = U3_DIR / f"u3_{step}.json"
        if u3p.exists():
            t3 = json.loads(u3p.read_text())["configs"]["t"]
            st["beside_u3_t"] = {"nll_u3": _nll(t3), "nll_here": _nll(c["A_t"]), "G_u3": t3["G"], "G_here": c["A_t"]["G"]}
        for L in LAYERS_B:
            st["B"][str(L)] = {"G": read_part(c, f"L{L}_", "G"), "nll": read_part(c, f"L{L}_", "nll")}
        res["steps"][str(step)] = st
    s = res["steps"].get(str(SCORED_STEP), {})
    res["outcome"] = s["A"]["nll"]["k50"]["label"] if "A" in s else f"refused: {s.get('refused')}"
    res["outcome_b"] = {L: x["G"]["k50"]["label"] for L, x in s.get("B", {}).items()}
    res["rho_values"] = [st[part][kd]["k50"]["rho"] for st in res["steps"].values() if "A" in st
                         for part in ("A",) for kd in ("nll", "G") if st[part][kd]["k50"]["rho"] is not None]
    write_record(out / "readings.json", res, require=["rho_values"] if res["rho_values"] else ["outcome"])
    return res


def beside_energy(out: Path) -> Dict:
    """Post hoc, beside (2026-12-21, after the read): per head, a null's energy on the calibration tokens against the
    span's, E‖P_j z‖² / E‖P z‖² (c cancels; the Frobenius sizes are equal, √r c), and D's alignment with −P. Needs the
    calibration pass again (GPU, ≈ 10 s a step); no configuration is run."""
    import torch
    from core.records import write_record
    from trackS_subspace import s2
    res = {"code": code_sha(), "post_hoc": True, "steps": {}}
    for step in STEPS:
        model, tok = s2.load(step)
        heads = s2.Heads(model)
        cal = calibration(model, tok, heads)
        plan = Plan(heads, cal, step)
        st = {}
        for k in KS:
            ratio = []
            for (l, h), row in plan.h.items():
                e = energy(row[f"P{k}"], row["S"])
                ratio.append(np.median([energy(plan.null_P(k, j, l, h), row["S"]) / e for j in range(N_NULL)]))
            st[f"k{k}"] = {"null_over_span_energy_median": float(np.median(ratio)),
                           "q10": float(np.quantile(ratio, 0.1)), "q90": float(np.quantile(ratio, 0.9))}
        st["plan"] = plan.summary()
        res["steps"][str(step)] = st
        print(step, json.dumps({k: v for k, v in st.items() if k != "plan"}), flush=True)
        del model, heads, plan
        gc.collect()
        torch.cuda.empty_cache()
    res["ratios"] = [res["steps"][str(s)][f"k{k}"]["null_over_span_energy_median"] for s in STEPS for k in KS]
    write_record(out / "beside_energy.json", res, require=["ratios"])
    return res


def _fmt(cell: Dict) -> str:
    if cell.get("rho") is None:
        return cell["label"]
    n = cell["null_rho"]
    return (f"ρ {cell['rho']:+.3f} → {cell['label']} (nulls ρ [{n['min']:+.3f}, {n['max']:+.3f}], beyond all "
            f"{cell['beyond_all_nulls']})")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=("run", "read", "beside"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--steps", type=int, nargs="*", default=list(STEPS))
    a = ap.parse_args(argv)
    if a.cmd == "run":
        a.out.mkdir(parents=True, exist_ok=True)
        for s in a.steps:
            run_step(s, a.out)
        return 0
    if a.cmd == "beside":
        beside_energy(a.out)
        return 0
    r = read(a.out)
    print("outcome (A, 1000, NLL, k = 50):", r["outcome"])
    for s, st in r["steps"].items():
        if "refused" in st:
            print(f"{s}: refused ({st['refused']})")
            continue
        for kd in ("nll", "G"):
            x = st["A"][kd]
            print(f"{s} A {kd}: base {x['base']:.4f} t {x['t']:.4f}; gate {x['gate']['pass']} "
                  f"(effect {x['gate']['effect']['label']}, half {x['gate']['half']['label']}, null "
                  f"{x['gate']['null_not']}/{x['gate']['null_of']})")
            for k in ("k50", "k10"):
                print(f"   {k}: {_fmt(x[k])}; r⁺ {_fmt(x[k]['r_plus'])}")
            for e in ("r50_fade", "r50_ls"):
                print(f"   {e}: {_fmt(x[e])}")
        for L, b in st["B"].items():
            g = b["G"]
            print(f"{s} L{L} G: damage {g['damage']:+.4f}; gate {g['gate']['pass']}; k50 {_fmt(g['k50'])}; "
                  f"r⁺ {_fmt(g['k50']['r_plus'])}; k10 {_fmt(g['k10'])}; NLL ρ50 {b['nll']['k50'].get('rho')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
