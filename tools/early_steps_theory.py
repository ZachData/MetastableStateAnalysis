"""
tools/early_steps_theory.py — predictions for training steps 0-8 from the init law alone
(``docs/EARLY_STEPS.md`` §2-§3). No training is run here and no weight is read.

Inputs: width d, depth L, the Gram recursion of ``tools.init_energy``, NeoX's LR ramp, and the
assumption that an early update is a sign step (|u| = 1 per entry).

    python -m tools.early_steps_theory            # the predictions table (CPU, minutes)
"""
import numpy as np

from tools import init_energy as ie
from trackC_writeup import x22_spread as xs

VAR = ie.VAR_PRE
PEAK_LR, WARMUP = 1e-3, 1430
SHAPES = {"70m": (512, 6), "160m": (768, 12), "410m": (1024, 24),
          "w768L18": (768, 18), "w1024L8": (1024, 8)}      # the last two: unrun when version 2 was written
TOL = 1e-3


def tau(checkpoint: int) -> float:
    """Summed LR of the updates in checkpoint ``checkpoint``: update k has rate PEAK (k-1)/WARMUP."""
    return PEAK_LR * sum(range(checkpoint)) / WARMUP


def _gauss(n=200):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / w.sum()


def mean_abs_gelu_mean(rho: float) -> float:
    """E_m |E_e gelu(m + e)|, m ~ N(0, VAR rho), e ~ N(0, VAR (1 - rho)): |gbar_j| of one neuron."""
    x, w = _gauss()
    m = np.sqrt(VAR * rho) * x
    f = (ie.gelu(m[:, None] + np.sqrt(VAR * (1 - rho)) * x[None, :]) * w[None, :]).sum(1)
    return float((w * np.abs(f)).sum())


def mean_gprime_sq() -> float:
    x, w = _gauss()
    z = np.sqrt(VAR) * x
    h = 1e-5
    return float((w * ((ie.gelu(z + h) - ie.gelu(z - h)) / (2 * h)) ** 2).sum())


def tokens(n=64, seed=0):
    return ie.sequences(n, seed)["repeated"]


def recursion(d: int, L: int, ids, seed=1, n_mc=100):
    """Gram matrices G_0..G_L at width d and depth L (``ie.recursion`` for an arbitrary shape)."""
    ie.SHAPES["tmp"] = (d, L, d // 64)
    return ie.recursion(ids, "tmp", np.random.default_rng(seed))


def forward_side(d: int, L: int, Gs):
    """Per block l: rho_l (mean cosine, diagonal included), K_l = |shift per unit summed LR|."""
    out = []
    for l in range(L):
        C = ie.normalise(Gs[l])
        rho = float(C.mean())
        a1 = d * np.sqrt(2 / np.pi) * np.sqrt(VAR * rho)        # ||abar||_1
        g1 = 4 * d * mean_abs_gelu_mean(rho)                    # ||gbar||_1
        out.append({"rho": rho, "a1": a1, "g1": g1, "K": np.sqrt(d) * (a1 + g1)})
    return out


def norm2(G, mean: bool) -> float:
    """|x|^2: version 1 took token 0, which attends only to itself and is the largest; version 2 the mean."""
    return float(np.mean(np.diag(G))) if mean else float(G[0, 0])


def backward_overlap(d: int, L: int, Gs, mean=False):
    """corr(delta_l, delta_top) under gradient independence: prod_{m >= l} (1 + chi_m)^(-1/2)."""
    Egp = mean_gprime_sq()
    chi = [(8 / 5 + 32 / 5 * Egp) * d / (L * L * norm2(Gs[m], mean)) for m in range(L)]
    return np.array([np.prod([1 / np.sqrt(1 + chi[m]) for m in range(l + 1, L)]) for l in range(L)]), np.array(chi)


def shift_norms(fwd, ov):
    """|D_l| per unit summed LR, l = 0..L: the shifts of blocks below l added with their sign overlap."""
    L = len(fwd)
    K = np.array([f["K"] for f in fwd])
    lo, hi = np.minimum.outer(ov, ov), np.maximum.outer(ov, ov)
    M = (2 / np.pi) * np.arcsin(np.clip(lo / hi, -1, 1))
    Q = np.outer(K, K) * M
    return np.array([np.sqrt(Q[:l, :l].sum()) for l in range(L + 1)])


def transported(fwd, ov):
    """D4' (version 2, after the first runs): |D_l| and cos(D_l, s_top) with the forward Jacobians.

    A writer's shift s_m = sign(delta_{m+1}) travels forward through the Jacobians its sign was read back
    through. By adjointness its component along delta_l is exactly |delta_{m+1}| / |delta_l| = ov_l / ov_m times
    what it was; the rest of the sign vector is taken to travel as a random direction (same growth)."""
    K = np.array([f["K"] for f in fwd])
    lo, hi = np.minimum.outer(ov, ov), np.maximum.outer(ov, ov)
    r = np.clip(lo / hi, -1, 1)
    D, cos = [0.0], [0.0]
    for l in range(1, len(fwd) + 1):
        g = ov[l - 1] / ov[:l]                       # forward growth from block m's output to state l
        par = np.sqrt(2 / np.pi) * float((K[:l] * g).sum())
        w = K[:l] * g
        perp2 = float(w @ ((2 / np.pi) * (np.arcsin(r[:l, :l]) - r[:l, :l])) @ w)
        D.append(float(np.sqrt(par * par + perp2)))
        cos.append(float(par * np.sqrt(2 / np.pi) * ov[l - 1] / D[-1]))
    return np.array(D), np.array(cos)


def energy_path(d: int, L: int, Gs, D, t: float, mean=False):
    """E1 per state after a common shift of norm t * D_l: cos -> cos + (1 - cos) a^2 / (1 + a^2)."""
    E = []
    for l in range(L + 1):
        C = ie.normalise(Gs[l])
        a2 = (t * D[l]) ** 2 / norm2(Gs[l], mean)
        C2 = C + (1 - C) * a2 / (1 + a2)
        E.append(float(np.exp(C2).sum() / (2 * C2.size)))
    return np.array(E)


def noise(d: int, L: int, Gs, seed=0):
    """(mu_l, sd_l) of each block's change of E1 at init (x22_spread's four terms)."""
    out = []
    for l in range(L):
        _, p = xs.terms(Gs[l], d, L, np.random.default_rng(1000 * seed + l))
        out.append((p["mu"], float(np.sqrt(xs.total_var(p)))))
    return out


def predicted_cos(fwd, ov, D):
    """cos(shift at state l, sign of the last block's back-signal), l = 0..L."""
    K = np.array([f["K"] for f in fwd])
    c = (2 / np.pi) * np.arcsin(np.clip(ov, -1, 1))
    return np.array([float((K[:l] * c[:l]).sum() / D[l]) if l else 0.0 for l in range(len(fwd) + 1)])


def predict(d: int, L: int, checkpoints=(0, 2, 3, 4, 5, 6, 8, 16), n=64, ids=None, propagate=False):
    ids = tokens(n) if ids is None else ids
    Gs = recursion(d, L, ids)
    fwd = forward_side(d, L, Gs)
    ov, chi = backward_overlap(d, L, Gs, propagate)
    D = shift_norms(fwd, ov)
    cos = predicted_cos(fwd, ov, D)
    if propagate:
        D, cos = transported(fwd, ov)
    ns = noise(d, L, Gs)
    E0 = energy_path(d, L, Gs, D, 0.0, propagate)
    rows = {}
    for c in checkpoints:
        t = tau(c)
        E = energy_path(d, L, Gs, D, t, propagate)
        push = np.diff(E) - np.diff(E0)
        # a common shift also multiplies a cosine's fluctuation by 1 - w = 1 / (1 + a^2)
        keep = np.array([1 / (1 + (t * D[l + 1]) ** 2 / norm2(Gs[l + 1], propagate)) for l in range(L)])
        ev = sum(xs.phi((-TOL * E[l] - ns[l][0] - push[l]) / (ns[l][1] * keep[l])) for l in range(L))
        rows[c] = {"tau": t, "exp_falls": float(ev), "push": push, "keep": keep, "mu": np.array([x[0] for x in ns]),
                   "shift_over_stream": [float(t * D[l] / np.sqrt(norm2(Gs[l], propagate))) for l in range(L + 1)]}
    return {"fwd": fwd, "overlap": ov, "chi": chi, "noise": ns, "rows": rows, "D": D, "cos_top": cos,
            "G_diag": np.array([norm2(G, propagate) for G in Gs])}


def freeze(path):
    """Write the predictions for the simulator's own prompts, before any run (docs/EARLY_STEPS.md §3)."""
    import json

    from tools import early_steps_sim as sim
    out = {}
    cks = tuple(range(9))
    for name, (d, L) in SHAPES.items():
        rs = [predict(d, L, cks, ids=ids) for ids in sim.eval_prompts()]
        out[name] = {
            "falls": {c: float(sum(r["rows"][c]["exp_falls"] for r in rs)) for c in cks},
            "shift_norm": {c: (tau(c) * rs[0]["D"]).tolist() for c in cks},
            "cos_top": rs[0]["cos_top"].tolist(),
            "sign_agree_block0_last": [float(1 - np.arccos(rs[0]["overlap"][i]) / np.pi) for i in (0, -1)],
            "push": {c: [r["rows"][c]["push"].tolist() for r in rs] for c in cks},
            "keep": {c: [r["rows"][c]["keep"].tolist() for r in rs] for c in cks},
            "mu": [r["rows"][0]["mu"].tolist() for r in rs]}
        print(name, "expected falls, 7 prompts:", {c: round(v, 3) for c, v in out[name]["falls"].items()})
        print(name, "predicted cos(shift, sign) at states L/2, L-1:",
              round(out[name]["cos_top"][L // 2], 3), round(out[name]["cos_top"][L - 1], 3))
        sn = out[name]["shift_norm"]
        print(name, "shift norm at state L/2 and L-1, checkpoints 4, 8:",
              [round(sn[c][l], 4) for c in (4, 8) for l in (L // 2, L - 1)])
    path.write_text(json.dumps(out) + "\n")


def main():
    import sys
    if sys.argv[1:2] == ["freeze"]:
        from pathlib import Path
        return freeze(Path(sys.argv[2]))
    for name, (d, L) in SHAPES.items():
        r = predict(d, L)
        ov = r["overlap"]
        agree = 1 - np.arccos(ov) / np.pi
        print(f"\n== {name} d={d} L={L}")
        print("backward overlap with the last block, blocks 0, L/2, L-1: "
              f"{ov[0]:.3f} {ov[L // 2]:.3f} {ov[-1]:.3f}; sign agreement {agree[0]:.3f} {agree[L // 2]:.3f} {agree[-1]:.3f}")
        print(f"K (shift per unit summed LR), block 0 / last: {r['fwd'][0]['K']:.3g} / {r['fwd'][-1]['K']:.3g}; "
              f"bias shift per unit LR: {np.sqrt(d):.3g}")
        for c, row in r["rows"].items():
            s = row["shift_over_stream"]
            z = row["push"] / np.array([x[1] for x in r["noise"]])
            print(f"checkpoint {c:2d}: tau {row['tau']:.2e}; shift/stream at state L/2 {s[L // 2]:.3f}, L-1 {s[L - 1]:.3f}; "
                  f"expected falls {row['exp_falls']:.4f}; median push/sd over blocks L/2.. {np.median(z[L // 2:]):.2f}")


if __name__ == "__main__":
    main()
