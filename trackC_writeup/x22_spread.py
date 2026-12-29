"""
X22 unit A (design-X22a.md): the finite-width spread of the init's one-layer change in E1, around §20's recursion.
CPU, NumPy. The forward and the law's draws are x22_step0's.

    python -m trackC_writeup.x22_spread cells    # conditional mu, sigma per (set, prompt, layer); resumes
    python -m trackC_writeup.x22_spread prior    # the same from the recursion's own Gram (no weights)
    python -m trackC_writeup.x22_spread dscale   # falls per draw at d = 256, 1024, 4096
    python -m trackC_writeup.x22_spread read
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from core.record_load import fingerprint
from core.records import write_record
from tools import init_energy as ie
from trackC_writeup import x22_step0 as s0

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data/trackC/x22/spread"
BETA, TOL = 1.0, 1e-3
M_HEAD, N_NEURON, DH, VAR = 48, 2000, 64, ie.VAR_PRE
SHAPE_D, SHAPE_L = 1024, 24
N_BOOT = 10_000

SETS = {"law": [(f"law{i:02d}", 20000 + i, 1.0) for i in range(40)],
        "p11": [(f"p11_{i:02d}", 30000 + i, 1.1) for i in range(10)],
        "p20": [(f"p20_{i:02d}", 31000 + i, 2.0) for i in range(10)],
        "real": [(f"real{s}", s, 1.0) for s in range(10)]}

_K_GRID = np.linspace(-1, 1, 801)
_K_VALS = None


def mlp_k(C):
    """E[gelu(u) gelu(v)] at correlation C: tools.init_energy's kernel, tabulated once."""
    global _K_VALS
    if _K_VALS is None:
        _K_VALS = ie.mlp_kernel(_K_GRID)
    return np.interp(np.clip(C, -1, 1), _K_GRID, _K_VALS)


def cosines(G):
    s = np.sqrt(np.diag(G))
    return G / np.outer(s, s)


def e1(G) -> float:
    """E1 (beta = 1) of the L2-normalised rows, from their Gram matrix; diagonal included."""
    return float(np.exp(BETA * cosines(G)).sum() / (2 * BETA * G.size))


def grad_e1(G):
    """dE1/dG, symmetric (K1 checks it against finite differences)."""
    n = len(G)
    s = np.sqrt(np.diag(G))
    C = G / np.outer(s, s)
    P = np.exp(BETA * C)
    F = P / (2 * n * n * np.outer(s, s))
    F[np.diag_indices(n)] -= (P * C).sum(1) / (2 * n * n * np.diag(G))
    return F


def terms(G, d: int, L: int, rng, m_head: int = M_HEAD, n_neuron: int = N_NEURON, sigma: bool = True):
    """(D, parts) for one block applied to a stream with Gram matrix ``G`` of width ``d``."""
    n, H = len(G), d // DH
    C = cosines(G)
    np.fill_diagonal(C, 1.0)
    w, V = np.linalg.eigh(C)
    R = (V * np.sqrt(np.clip(w, 0, None))).astype(np.float32)
    C32 = C.astype(np.float32)
    mean_aca = np.zeros((n, n), np.float32)
    Avs = []
    for _ in range(m_head):
        xi = rng.standard_normal((n, n), dtype=np.float32)
        A = ie.causal_softmax(np.float32(VAR) * (R @ xi @ R.T)).astype(np.float32)
        mean_aca += A @ C32 @ A.T
        if sigma:
            v = np.float32(np.sqrt(VAR)) * (R @ rng.standard_normal((n, DH), dtype=np.float32))
            Avs.append(A @ v)
    mean_aca /= m_head
    D = (8 * d / (5 * L * L)) * mean_aca.astype(np.float64) + (16 * d / (L * L)) * mlp_k(C)
    D = (D + D.T) / 2
    if not sigma:
        return D, {}
    F = grad_e1(G + D)
    F32 = F.astype(np.float32)
    t = np.array([float(np.sum((F32 @ Av) * Av, dtype=np.float64)) for Av in Avs])
    U = ie.gelu(np.float32(np.sqrt(VAR)) * (R @ rng.standard_normal((n, n_neuron), dtype=np.float32))).astype(np.float32)
    u = np.sum((F32 @ U) * U, axis=0, dtype=np.float64)
    FG, FD = F @ G, F @ D
    return D, {"mu": e1(G + D) - e1(G),
               "s2_cross": float(4 * np.sum(FG * FD.T) / d),
               "s2_quad": float(2 * np.sum(FD * FD.T) / d),
               "s2_head": float((4 / L ** 2) ** 2 * H * np.var(t, ddof=1)),
               "s2_mlp": float((16 * d / L ** 2) ** 2 * np.var(u, ddof=1) / (4 * d)),
               "m_head": m_head, "H": H}


def total_var(c: dict) -> float:
    """The four terms plus the Monte Carlo error of mu's attention part."""
    return c["s2_cross"] + c["s2_quad"] + c["s2_head"] * (1 + c["H"] / c["m_head"]) + c["s2_mlp"]


def phi(x: float) -> float:
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


def fall_p(c: dict) -> float:
    """P((E_prev - E_next) / E_prev > TOL) under mu, sigma."""
    return phi((-TOL * c["e_prev"] - c["mu"]) / np.sqrt(total_var(c)))


# ── conditional cells ───────────────────────────────────────────────────────

def code_sha() -> str:
    return fingerprint(__file__, REPO / "tools/init_energy.py", REPO / "trackC_writeup/x22_step0.py",
                       REPO / "core/metrics.py")


def done(path: Path) -> bool:
    return path.exists() and json.loads(path.read_text())["code"] == code_sha()


def one_set(job) -> str:
    kind, name, seed, scale = job
    path = OUT / "cells" / f"{name}.json"
    if done(path):
        return f"{name} (kept)"
    rows, vocab = s0.prompt_rows(s0.real_records())
    W = s0.real_weights(seed, vocab) if kind == "real" else s0.draw_weights(np.random.default_rng(seed), len(vocab),
                                                                           scale)
    idx = list(SETS).index(kind)
    cells, v_obs = {}, 0
    for j, (p, r) in enumerate(rows.items()):
        X = [x.astype(np.float64) for x in s0.states(r, W)]
        grams = [x @ x.T for x in X]
        e = [e1(G) for G in grams]
        out = []
        for l in range(SHAPE_L):
            _, c = terms(grams[l], SHAPE_D, SHAPE_L, np.random.default_rng([idx, seed, j, l]))
            c.update(e_prev=e[l], de=e[l + 1] - e[l])
            v_obs += (e[l] - e[l + 1]) / e[l] > TOL
            out.append(c)
        cells[p] = out
    write_record(path, {"name": name, "kind": kind, "rng": seed, "out_scale": scale, "cells": cells,
                        "v_obs": int(v_obs), "code": code_sha()}, require=("cells",))
    return f"{name} v={int(v_obs)}"


def run_cells(workers: int) -> int:
    jobs = [(kind, *job) for kind in ("law", "real", "p20", "p11") for job in SETS[kind]]
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=4) as pool:
        for msg in pool.imap_unordered(one_set, jobs):
            print(msg, flush=True)
    return 0


# ── the recursion's own prediction ──────────────────────────────────────────

def prior_one(ids, d: int, L: int, seed) -> list:
    ids = np.asarray(ids)
    G = VAR * (ids[:, None] == ids[None, :]).astype(np.float64)
    out = []
    for l in range(L):
        D, c = terms(G, d, L, np.random.default_rng([*seed, l]))
        c.update(e_prev=e1(G))
        out.append(c)
        G = G + D
    return out


def prior_job(job) -> tuple:
    p, r, j = job
    return p, prior_one(r, SHAPE_D, SHAPE_L, (90, j))


def run_prior(workers: int) -> int:
    path = OUT / "prior.json"
    if done(path):
        return 0
    rows, _ = s0.prompt_rows(s0.real_records())
    with mp.get_context("spawn").Pool(min(workers, len(rows))) as pool:
        cells = dict(pool.map(prior_job, [(p, r, j) for j, (p, r) in enumerate(rows.items())]))
    write_record(path, {"cells": cells, "code": code_sha()}, require=("cells",))
    return 0


# ── X2: width ───────────────────────────────────────────────────────────────

WIDTHS = {256: 200, 1024: 200, 4096: 30}


def dscale_job(job) -> tuple:
    d, name, ids, i = job
    ie.SHAPES[f"d{d}"] = (d, SHAPE_L, d // DH)
    X = ie.forward(ids, f"d{d}", np.random.default_rng([d, i, int(name == "repeated")]))
    e = np.array([e1(x @ x.T) for x in X])
    rel = (e[:-1] - e[1:]) / e[:-1]
    return d, name, [float(r) for r in rel]


def run_dscale(workers: int) -> int:
    path = OUT / "dscale.json"
    if done(path):
        return 0
    seqs = ie.sequences()
    res = {}
    for d, n in WIDTHS.items():
        jobs = [(d, name, ids, i) for name, ids in seqs.items() for i in range(n)]
        with mp.get_context("spawn").Pool(2 if d == 4096 else workers, maxtasksperchild=20) as pool:
            for d_, name, rel in pool.imap(dscale_job, jobs):
                res.setdefault(f"{d_}_{name}", {"rel_drop": []})["rel_drop"].append(rel)
        for name, ids in seqs.items():
            res[f"{d}_{name}"]["prior"] = prior_one(ids, d, SHAPE_L, (91, d, int(name == "repeated")))
        print(d, "done", flush=True)
    write_record(path, {"runs": res, "code": code_sha()}, require=("runs",))
    return 0


# ── the read ────────────────────────────────────────────────────────────────

def load(name: str) -> dict:
    r = json.loads((OUT / name).read_text())
    if r["code"] != code_sha():
        raise RuntimeError(f"{name} is of another code: re-run")
    return r


def zs(rec: dict) -> np.ndarray:
    """(prompts, layers) standardized changes of one set."""
    return np.array([[(c["de"] - c["mu"]) / np.sqrt(total_var(c)) for c in cs] for cs in rec["cells"].values()])


def expected_v(cells: dict) -> float:
    return float(sum(fall_p(c) for cs in cells.values() for c in cs))


def close(a: float, b: float, rel: float) -> bool:
    return abs(a - b) <= max(rel * abs(b), 0.5)


def read() -> int:
    sets = {k: [load(f"cells/{n}.json") for n, _, _ in v] for k, v in SETS.items()}
    Z = {k: np.stack([zs(r) for r in v]) for k, v in sets.items()}       # (sets, prompts, layers)
    law = Z["law"]
    per_layer_sd = law.std(axis=(0, 1), ddof=1)
    p1 = {"mean": float(law.mean()), "sd": float(law.std(ddof=1)), "per_layer_sd": per_layer_sd.tolist(),
          "per_layer_mean": law.mean(axis=(0, 1)).tolist(),
          "layers_in_band": int(((per_layer_sd >= 0.7) & (per_layer_sd <= 1.35)).sum())}
    p1["holds"] = bool(abs(p1["mean"]) <= 0.2 and 0.85 <= p1["sd"] <= 1.15 and p1["layers_in_band"] >= 22)

    prior = load("prior.json")["cells"]
    draws200 = [json.loads(p.read_text()) for p in sorted((s0.OUT / "draws").glob("draw*.json"))]
    if len(draws200) != s0.N_DRAWS or any(r["code"] != s0.code_sha() for r in draws200):
        raise RuntimeError("design-X22.md's 200 draws are incomplete or of another code")
    obs200 = np.array([r["v"] for r in draws200], float)
    p2 = {"expected_v": expected_v(prior), "draws_mean_v": float(obs200.mean())}
    p2["holds"] = bool(close(p2["expected_v"], p2["draws_mean_v"], 0.25))

    p3 = {k: {"expected": float(np.mean([expected_v(r["cells"]) for r in v])),
              "observed": float(np.mean([r["v_obs"] for r in v])),
              "per_set": [[r["name"], expected_v(r["cells"]), r["v_obs"]] for r in v]} for k, v in sets.items()}
    p3["holds"] = bool(close(p3["law"]["expected"], p3["law"]["observed"], 0.25))

    rng = np.random.default_rng(0)
    boot = np.array([[s.mean(), s.std(ddof=1)]
                     for s in (law[rng.choice(len(law), 10, replace=False)] for _ in range(N_BOOT))])
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)

    def word(z) -> dict:
        m, s = float(z.mean()), float(z.std(ddof=1))
        inside = lo[0] <= m <= hi[0] and lo[1] <= s <= hi[1]
        return {"mean": m, "sd": s, "word": "as the law" if inside else "not as the law",
                "per_layer_mean": z.mean(axis=(0, 1)).tolist()}

    p4 = {"band_mean": [float(lo[0]), float(hi[0])], "band_sd": [float(lo[1]), float(hi[1])],
          **{k: word(Z[k]) for k in ("real", "p11", "p20")},
          "per_seed": [[r["name"], float(z.mean()), float(z.std(ddof=1))] for r, z in zip(sets["real"], Z["real"])]}
    p4["word"] = p4["real"]["word"] if p4["p20"]["word"] == "not as the law" else "refused: x2 reads as the law"
    if not p1["holds"]:
        p4["word"] += " (uncalibrated: P1 fails)"

    shares = {t: float(np.mean([c[t] / total_var(c) for r in sets["law"] for cs in r["cells"].values() for c in cs]))
              for t in ("s2_cross", "s2_quad", "s2_head", "s2_mlp")}

    ds = load("dscale.json")["runs"]
    x2 = {}
    for key, r in ds.items():
        rel = np.array(r["rel_drop"])
        falls = (rel > TOL).sum(1)
        x2[key] = {"draws": len(rel), "observed": float(falls.mean()),
                   "expected": float(sum(fall_p(c) for c in r["prior"])),
                   "share_with_a_fall": float((falls > 0).mean()),
                   "largest_drop": float(rel.max()),
                   "median_drop": float(np.median(rel[rel > TOL])) if (rel > TOL).any() else 0.0}
    shrinks, theory = {}, all(close(v["expected"], v["observed"], 0.30) for v in x2.values())
    for name in ("distinct", "repeated"):
        o = [x2[f"{d}_{name}"]["observed"] for d in WIDTHS]
        shrinks[name] = bool(o[0] >= o[1] >= o[2] and o[2] < o[0])

    out = {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "var_shares_law": shares,
           "X2": {"cells": x2, "rate_shrinks": shrinks, "theory_has_rate": bool(theory)}, "code": code_sha()}
    write_record(OUT / "reading.json", out, require=("P1", "P4"),
                 allow_constant={"P1": "layer lists may hold equal values", "P4": "same"})
    short = {"P1": {k: p1[k] for k in ("mean", "sd", "layers_in_band", "holds")}, "P2": p2,
             "P3": {k: (v if k == "holds" else {m: v[m] for m in ("expected", "observed")}) for k, v in p3.items()},
             "P4": {k: (v if not isinstance(v, dict) else {m: v[m] for m in ("mean", "sd", "word")})
                    for k, v in p4.items() if k != "per_seed"},
             "var_shares_law": shares, "X2": out["X2"]}
    print(json.dumps(short, indent=1))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("cells", "prior", "dscale", "read"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("X22_WORKERS", "4")))
    a = ap.parse_args()
    if a.cmd == "read":
        raise SystemExit(read())
    raise SystemExit({"cells": run_cells, "prior": run_prior, "dscale": run_dscale}[a.cmd](a.workers))
