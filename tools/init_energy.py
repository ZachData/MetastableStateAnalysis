"""
tools/init_energy.py — the interaction energy of a Pythia-shaped network at step 0
(`MATH_TRAINING_SYMMETRY.md` §20): an infinite-width Gram recursion beside a
finite-width NumPy GPT-NeoX forward. No checkpoint is read; the weights are
drawn from small_init / wang_init.

    python -m tools.init_energy            # prints the §20 tables (CPU, ~minutes)
"""
import argparse

import numpy as np

VAR_PRE = 0.4  # d * small_init**2 = 2/5: the variance of q, k, v and MLP pre-activations
SHAPES = {"410m": (1024, 24, 16), "70m": (512, 6, 8)}
BETAS = (1.0, 5.0)
LN_EPS = 1e-5  # Pythia's layer_norm_eps; 2.6 % of the 410m embedding variance 2/(5d)


def gelu(x):
    # exact GeLU through the Abramowitz-Stegun erf approximation (error about 1e-7)
    t = x / np.sqrt(2.0)
    a = 1.0 / (1.0 + 0.3275911 * np.abs(t))
    y = 1 - (((((1.061405429 * a - 1.453152027) * a) + 1.421413741) * a - 0.284496736) * a
             + 0.254829592) * a * np.exp(-t * t)
    return 0.5 * x * (1 + np.sign(t) * y)


def normalise(G):
    s = np.sqrt(np.diag(G))
    return G / np.outer(s, s)


def mlp_kernel(C, var=VAR_PRE, n=80):
    """k(c) = E[gelu(u) gelu(v)] by Gauss-Hermite quadrature, elementwise in C."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    s = np.sqrt(var)
    grid = np.linspace(-1, 1, 801)
    U = gelu(s * x)
    vals = []
    for c in grid:
        V = gelu(s * (c * x[:, None] + np.sqrt(max(1 - c * c, 0.0)) * x[None, :]))
        vals.append(np.sum(w[:, None] * w[None, :] * U[:, None] * V))
    return np.interp(np.clip(C, -1, 1), grid, vals)


def causal_softmax(S):
    n = S.shape[-1]
    S = np.where(np.tril(np.ones((n, n), bool)), S, -np.inf)
    S = S - S.max(-1, keepdims=True)
    P = np.exp(S)
    return P / P.sum(-1, keepdims=True)


def attention_gram(C, rng, n_mc=200):
    w, V = np.linalg.eigh(C)
    R = V * np.sqrt(np.clip(w, 0, None))
    out = 0
    for _ in range(n_mc):
        A = causal_softmax(VAR_PRE * R @ rng.standard_normal(C.shape) @ R.T)
        out = out + A @ C @ A.T
    return out / n_mc


def recursion(ids, shape, rng, attn=True, mlp=True):
    """Gram matrices G_0..G_L."""
    d, L, _ = SHAPES[shape]
    ids = np.asarray(ids)
    Gs = [VAR_PRE * (ids[:, None] == ids[None, :]).astype(float)]
    for _ in range(L):
        G = Gs[-1]
        C = normalise(G)
        add = 0
        if attn:
            add = add + 8 * d / (5 * L * L) * attention_gram(C, rng)
        if mlp:
            add = add + 16 * d / (L * L) * mlp_kernel(C)
        Gs.append(G + add)
    return Gs


def rotary(x, base=10000.0):
    """x: (heads, n, r) rotated part, GPT-NeoX's rotate-half form."""
    n, r = x.shape[1], x.shape[2]
    inv = base ** (-np.arange(0, r, 2) / r)
    ang = np.arange(n)[:, None] * inv[None, :]
    ang = np.concatenate([ang, ang], -1)
    half = np.concatenate([-x[..., r // 2:], x[..., :r // 2]], -1)
    return x * np.cos(ang) + half * np.sin(ang)


def forward(ids, shape, rng):
    """Stream states after 0..L blocks, one fresh draw of the weights."""
    d, L, H = SHAPES[shape]
    dh = d // H
    r = dh // 4
    ss, sw = np.sqrt(2 / (5 * d)), 2 / (L * np.sqrt(d))
    ids = np.asarray(ids)
    n = len(ids)
    E = rng.standard_normal((ids.max() + 1, d)) * ss
    x = E[ids]
    states = [x]
    for _ in range(L):
        z = x - x.mean(1, keepdims=True)
        z = z / np.sqrt((z * z).mean(1, keepdims=True) + LN_EPS)
        qkv = (z @ (rng.standard_normal((d, 3 * d)) * ss)).reshape(n, H, 3 * dh).transpose(1, 0, 2)
        q, k, v = qkv[..., :dh], qkv[..., dh:2 * dh], qkv[..., 2 * dh:]
        q = np.concatenate([rotary(q[..., :r]), q[..., r:]], -1)
        k = np.concatenate([rotary(k[..., :r]), k[..., r:]], -1)
        A = causal_softmax(q @ k.transpose(0, 2, 1) / np.sqrt(dh))
        o = (A @ v).transpose(1, 0, 2).reshape(n, d) @ (rng.standard_normal((d, d)) * sw)
        h = gelu(z @ (rng.standard_normal((d, 4 * d)) * ss))
        x = x + o + h @ (rng.standard_normal((4 * d, d)) * sw)
        states.append(x)
    return states


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def cos_of_states(X):
    u = unit(X)
    return u @ u.T


def centred(C):
    """Cosine matrix of the unit rows after removing their mean and renormalising (Gram only)."""
    n = len(C)
    J = np.eye(n) - 1.0 / n
    return normalise(J @ C @ J)


def energy(C, beta):
    return np.exp(beta * C).sum() / (2 * beta * C.size)


def falls(Cs, beta, frame):
    """Layer transitions 1->2 .. L-1->L, and 0->1, where E falls by more than 1e-9."""
    E = [energy(centred(C) if frame == "centred" else C, beta) for C in Cs]
    return [l for l in range(len(E) - 1) if E[l + 1] < E[l] - 1e-9]


def sequences(n=64, seed=0):
    rng = np.random.default_rng(seed)
    rep = rng.permutation(np.concatenate([np.arange(48), np.arange(16)]))
    return {"distinct": np.arange(n), "repeated": rep}


def off_mean(C):
    return C[~np.eye(len(C), dtype=bool)].mean()


def same_id_mean(C, ids):
    m = (ids[:, None] == ids[None, :]) & ~np.eye(len(ids), dtype=bool)
    return C[m].mean() if m.any() else float("nan")


def run(shape, name, ids, draws):
    rec = [normalise(G) for G in recursion(ids, shape, np.random.default_rng(1))]
    fin = [[cos_of_states(X) for X in forward(ids, shape, np.random.default_rng(100 + s))]
           for s in range(draws)]
    L = len(rec) - 1
    cos_f = np.array([[off_mean(C) for C in Cs] for Cs in fin]).mean(0)
    cos_r = np.array([off_mean(C) for C in rec])
    print(f"\n== {shape} {name} (L={L}, {draws} draws)")
    print("layer " + " ".join(f"{l:5d}" for l in range(L + 1)))
    print("rec   " + " ".join(f"{c:5.3f}" for c in cos_r))
    print("fin   " + " ".join(f"{c:5.3f}" for c in cos_f))
    print(f"max |rec - fin| = {np.abs(cos_r - cos_f).max():.4f}")
    if name == "repeated":
        print("same-id rec " + " ".join(f"{same_id_mean(C, ids):5.3f}" for C in rec))
        print("same-id fin " + " ".join(
            f"{np.mean([same_id_mean(Cs[l], ids) for Cs in fin]):5.3f}" for l in range(L + 1)))
    for frame in ("raw", "centred"):
        for b in BETAS:
            per = [falls(Cs, b, frame) for Cs in fin]
            print(f"{frame:7s} beta {b:g}: recursion falls at {falls(rec, b, frame)}; "
                  f"draws with a fall {sum(bool(p) for p in per)}/{draws}, "
                  f"falls per draw {[len(p) for p in per]}, layers {sorted(set(sum(per, [])))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=10)
    a = ap.parse_args()
    for shape in SHAPES:
        for name, ids in sequences().items():
            run(shape, name, ids, a.draws)


if __name__ == "__main__":
    main()
