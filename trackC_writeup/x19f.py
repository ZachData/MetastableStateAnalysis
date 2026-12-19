"""X19f: does C8′'s carried Adam step at 256 push the heads toward the OV turn? (`design-X19.md` "X19f").

    METS_DATA=<main>/data python -m trackC_writeup.x19f gate
    METS_DATA=<main>/data python -m trackC_writeup.x19f read

CPU, float64, stored files only. Per head g_h(u) = d rho_h(W + eps u) / d eps at 0 (rho: X19a's projector cosine),
for the Adam directions of five states and random directions; analytic, checked against a central difference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from core.records import write_record

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("METS_DATA", REPO / "data"))
OUT = DATA / "trackC" / "x19" / "2026-12-16-f"
A0_ROOT = Path("/run/media/system/HDD_1TB/mets_data/c4/A0/ckpt")
N_RAND = 200             # Blocked 240 (a), the user's 2026-12-17: 200 reference draws, read at their 2.5 / 97.5 % quantiles
Q_LO, Q_HI = 0.025, 0.975
N_NULL = 10
N_BOOT = 5000
N_PERM = 5000
SEED = 20261217
FD_EPS = 1e-6
FD_TOL = 1e-5            # placed: float64 central difference against the analytic derivative, relative
RHO_TOL = 1e-12          # placed: two float64 routes to the same trace and norm
ETA = 1.58e-3            # E's window rate (c8ps3d_replay FACTOR x c4_train PEAK), for the beside's E2 change


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/x19f.py").read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- per-head algebra (pure numpy; tested)


def v_rows(h: int, dh: int) -> slice:
    """Rows of head h's V block inside GPT-NeoX's fused qkv weight (per head: q, k, v blocks of dh rows)."""
    return slice(h * 3 * dh + 2 * dh, h * 3 * dh + 3 * dh)


def heads(qkv: np.ndarray, dense: np.ndarray, n_heads: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    dh = dense.shape[1] // n_heads
    return [(qkv[v_rows(h, dh)], dense[:, h * dh:(h + 1) * dh]) for h in range(n_heads)]


def rho_VO(V: np.ndarray, O: np.ndarray) -> float:
    dh = V.shape[0]
    return float(np.trace(V @ O) / (np.sqrt(dh) * np.linalg.norm(O @ V)))


def grad_rho_VO(V, O, dV, dO) -> float:
    """d rho along (dV, dO), rho = tr(V O) / (sqrt(dh) ||O V||_F)."""
    dh = V.shape[0]
    OV = O @ V
    t, n = float(np.trace(V @ O)), float(np.linalg.norm(OV))
    dt = float(np.trace(dV @ O) + np.trace(V @ dO))
    dn = float((OV * (dO @ V + O @ dV)).sum()) / n
    return (dt * n - t * dn) / (np.sqrt(dh) * n * n)


def rho_grads(V, O) -> Tuple[np.ndarray, np.ndarray]:
    """(d rho / d V, d rho / d O)."""
    dh = V.shape[0]
    OV = O @ V
    t, n = float(np.trace(V @ O)), float(np.linalg.norm(OV))
    gV = (O.T * n - t * (O.T @ OV) / n) / (np.sqrt(dh) * n * n)
    gO = (V.T * n - t * (OV @ V.T) / n) / (np.sqrt(dh) * n * n)
    return gV, gO


def g_all(W: Dict[str, np.ndarray], U: Dict[str, np.ndarray], n_layers: int, n_heads: int) -> np.ndarray:
    """(layers, heads) of d rho along U, divided by U's norm on the V and O parts of the attention weights (the parts
    rho depends on; Q and K left out: Blocked 240 (a), `/challenge-pr` on #485 finding 4)."""
    nrm = np.sqrt(vo_sq_norm(U, n_layers, n_heads))
    out = np.zeros((n_layers, n_heads))
    for li in range(n_layers):
        q, o = attn_keys(n_layers)[2 * li], attn_keys(n_layers)[2 * li + 1]
        hw, hu = heads(W[q], W[o], n_heads), heads(U[q], U[o], n_heads)
        for h, ((V, O), (dV, dO)) in enumerate(zip(hw, hu)):
            out[li, h] = grad_rho_VO(V, O, dV, dO) / nrm
    return out


def vo_sq_norm(U: Dict[str, np.ndarray], n_layers: int, n_heads: int) -> float:
    """Squared norm of U on every head's V rows (in the fused qkv) and on the dense (O) weights."""
    tot = 0.0
    for li in range(n_layers):
        q, o = attn_keys(n_layers)[2 * li], attn_keys(n_layers)[2 * li + 1]
        tot += sum(float((dV ** 2).sum()) + float((dO ** 2).sum()) for dV, dO in heads(U[q], U[o], n_heads))
    return tot


def attn_keys(n_layers: int) -> List[str]:
    k = []
    for li in range(n_layers):
        k += [f"gpt_neox.layers.{li}.attention.query_key_value.weight", f"gpt_neox.layers.{li}.attention.dense.weight"]
    return k


def rho_all(W, n_layers, n_heads) -> np.ndarray:
    ks = attn_keys(n_layers)
    return np.array([[rho_VO(V, O) for V, O in heads(W[ks[2 * li]], W[ks[2 * li + 1]], n_heads)]
                     for li in range(n_layers)])


def e2_all(W, n_layers, n_heads) -> np.ndarray:
    from trackC_writeup.c9_u2 import attractive_fraction
    ks = attn_keys(n_layers)
    return np.array([[attractive_fraction(V @ O) for V, O in heads(W[ks[2 * li]], W[ks[2 * li + 1]], n_heads)]
                     for li in range(n_layers)])


def steepest(W, n_layers, n_heads) -> Dict[str, np.ndarray]:
    """-grad_W sum_h rho_h on the attention weights (zero elsewhere in those tensors)."""
    ks = attn_keys(n_layers)
    U = {k: np.zeros_like(W[k]) for k in ks}
    for li in range(n_layers):
        q, o = ks[2 * li], ks[2 * li + 1]
        dh = W[o].shape[1] // n_heads
        for h, (V, O) in enumerate(heads(W[q], W[o], n_heads)):
            gV, gO = rho_grads(V, O)
            U[q][v_rows(h, dh)] -= gV
            U[o][:, h * dh:(h + 1) * dh] -= gO
    return U


def random_like(norms: Dict[str, float], shapes: Dict[str, tuple], seed: str) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:12], 16))
    out = {}
    for k, s in shapes.items():
        x = rng.standard_normal(s)
        out[k] = x * norms[k] / np.linalg.norm(x)
    return out


def label_f1(med: float, rand_meds: np.ndarray) -> str:
    """Against the reference draws' 2.5 / 97.5 % quantiles (Blocked 240 (a); was their min / max over 20 draws)."""
    lo, hi = np.quantile(np.asarray(rand_meds, float), [Q_LO, Q_HI])
    if med < lo:
        return "toward the turn"
    if med > hi:
        return "away"
    return "not separated"


def label_f2(r: float, p: float) -> str:
    return "points the heads the way they turn" if (r > 0 and p < 0.05) else "not aligned"


def label_f3(lo: float, hi: float) -> str:
    if lo > 0:
        return "the excess-carrying m pushes further toward the turn"
    if hi < 0:
        return "the other way"
    return "no difference"


def reading_f(f1: str, f3: str) -> str:
    """The frozen rule (design-X19.md "X19f"): an (f3) "the other way" is "not linked at 256", not the no-difference
    reading (CodeRabbit on #486; the first version sent it there)."""
    if f1 == "toward the turn" and f3.startswith("the excess-carrying"):
        return "one event"
    if f1 == "toward the turn" and f3 == "no difference":
        return "the step pushes toward the turn, but the excess's m no more than another's"
    return "not linked at 256"


def spearman_perm(x, y, rng, n=N_PERM) -> Tuple[float, float]:
    from scipy.stats import spearmanr
    x, y = np.ravel(x), np.ravel(y)
    r = float(spearmanr(x, y)[0])
    ge = sum(float(spearmanr(x, rng.permutation(y))[0]) >= r for _ in range(n))
    return r, (1 + ge) / (1 + n)


def paired_ci(d: np.ndarray, rng, n=N_BOOT) -> Tuple[float, float, float]:
    d = np.ravel(d)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = np.median(d[idx], axis=1)
    return float(np.median(d)), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


# ---------------------------------------------------------------- the stored files


def _weights(step: int) -> Dict[str, np.ndarray]:
    from safetensors.numpy import load_file
    sd = load_file(str(A0_ROOT / f"step{step}" / "model.safetensors"))
    return {k: v.astype(np.float64) for k, v in sd.items()}


def _states() -> Tuple[Dict[str, Dict[str, Dict[str, np.ndarray]]], dict]:
    """name -> {'m', 'v', 'step'} per state, in the model's parameter names; and the files' digests."""
    import torch
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_bk as bk
    from trackC_writeup import c8ps3f_beside as fb
    from trackC_writeup import c8ps3f_train as tf_
    from trackC_writeup import c8ps3g_train as tg_
    from trackC_writeup import c8ps3v_train as tv
    if (ct.BETAS, ct.EPS) != ((fb.BETA1, fb.BETA2), fb.EPS):
        raise Refused("betas")
    model = ct.build("cpu")
    names = fb.optimizer_names(model, ct.make_opt(model))
    files = {"OWN": bk.REBUILD / "A0" / "resume.pt", "T288": tv.ROOT / tv.REPLAY / "state288.pt",
             "F256": tf_.ROOT / tf_.REBUILD / "state256.pt", "G256": tg_.ROOT / tg_.REBUILD / "state256.pt"}
    out, sha = {}, {}
    for key, p in files.items():
        st = torch.load(p, map_location="cpu", weights_only=False)
        sha[key] = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        S = st["opt"]["state"]
        if len(S) != len(names):
            raise Refused(f"{key}: {len(S)} state entries, {len(names)} parameters")
        out[key] = {names[i]: {"m": S[i]["exp_avg"].double().numpy(), "v": S[i]["exp_avg_sq"].double().numpy(),
                               "step": int(float(S[i]["step"]))} for i in S}
    return out, sha


def direction(m_src: dict, v_src: dict, keys: List[str], step: int) -> Dict[str, np.ndarray]:
    from trackC_writeup.c8ps3d_replay import adam_direction
    from trackC_writeup import c4_train as ct
    return {k: adam_direction(m_src[k]["m"], v_src[k]["v"], step, ct.BETAS, ct.EPS).reshape(m_src[k]["m"].shape) for k in keys}


EXPECT_STEP = {"OWN": 256, "T288": 288, "F256": 256, "G256": 256}


def build(n_layers: int):
    st, sha = _states()
    for k, s in EXPECT_STEP.items():
        got = {e["step"] for e in st[k].values()}
        if got != {s}:
            raise Refused(f"{k}: step counters {got}, expected {s}")
    keys = attn_keys(n_layers)
    U = {"OWN": direction(st["OWN"], st["OWN"], keys, 256),
         "XV": direction(st["OWN"], st["T288"], keys, 256),
         "XM": direction(st["T288"], st["OWN"], keys, 256),
         "XA": direction(st["T288"], st["T288"], keys, 288),
         "XF": direction(st["F256"], st["F256"], keys, 256),
         "XG": direction(st["G256"], st["G256"], keys, 256)}
    return U, sha


def _shape(W):
    n_layers = sum(1 for k in W if k.endswith("attention.dense.weight"))
    cfg = json.loads((A0_ROOT / "step256" / "config.json").read_text())
    return n_layers, int(cfg["num_attention_heads"])


def geometry(W) -> list:
    """[layers, heads, head width], refused unless the heads tile the residual width."""
    n_layers, n_heads = _shape(W)
    d = W[next(k for k in W if k.endswith("attention.dense.weight"))].shape[0]
    if d % n_heads:
        raise Refused(f"{n_heads} heads do not tile width {d}")
    return [n_layers, n_heads, d // n_heads]


def known(W, U, n_layers, n_heads) -> dict:
    """g against a central difference on every head; rho against a direct d x d route."""
    ks = attn_keys(n_layers)
    worst_g, worst_r = 0.0, 0.0
    for li in range(n_layers):
        q, o = ks[2 * li], ks[2 * li + 1]
        for h, ((V, O), (dV, dO)) in enumerate(zip(heads(W[q], W[o], n_heads), heads(U[q], U[o], n_heads))):
            s = FD_EPS / max(np.linalg.norm(dV) + np.linalg.norm(dO), 1e-300)
            fd = (rho_VO(V + s * dV, O + s * dO) - rho_VO(V - s * dV, O - s * dO)) / (2 * s)
            an = grad_rho_VO(V, O, dV, dO)
            worst_g = max(worst_g, abs(fd - an) / max(abs(an), 1e-12))
            M = O @ V
            Q = np.linalg.qr(O)[0]
            direct = float(np.trace(Q.T @ M @ Q) / (np.sqrt(V.shape[0]) * np.linalg.norm(M)))
            worst_r = max(worst_r, abs(direct - rho_VO(V, O)))
    if worst_g > FD_TOL or worst_r > RHO_TOL:
        raise Refused(f"known answers: g {worst_g:.2e}, rho {worst_r:.2e}")
    return {"g_vs_fd_max_rel": worst_g, "rho_direct_max_abs": worst_r}


def rand_meds(W, norms, shapes, n_layers, n_heads, tag: str, n: int) -> np.ndarray:
    return np.array([np.median(g_all(W, random_like(norms, shapes, f"x19f-{tag}-{k}"), n_layers, n_heads))
                     for k in range(n)])


def weights_sha(W: Dict) -> str:
    """One digest over every tensor of the step-256 weights (name, dtype, shape, bytes), in name order."""
    h = hashlib.sha256()
    for k in sorted(W):
        x = np.ascontiguousarray(np.asarray(W[k]))
        h.update(f"{k}|{x.dtype}|{x.shape}|".encode())
        h.update(x.tobytes())
    return h.hexdigest()[:12]


def gate(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    W = _weights(256)
    n_layers, n_heads = _shape(W)
    U, sha = build(n_layers)
    keys = attn_keys(n_layers)
    norms = {k: float(np.linalg.norm(U["OWN"][k])) for k in keys}
    shapes = {k: W[k].shape for k in keys}
    res = {"code": code_sha(), "state_sha256_12": sha, "weights_sha256_12": weights_sha(W),
           "geometry": geometry(W), "known": known(W, U["OWN"], n_layers, n_heads)}
    rm = rand_meds(W, norms, shapes, n_layers, n_heads, "rand", N_RAND)
    P = steepest(W, n_layers, n_heads)
    gp = g_all(W, P, n_layers, n_heads)
    res["planted_f1"] = label_f1(float(np.median(gp)), rm)
    rng = np.random.default_rng(SEED)
    gr = g_all(W, random_like(norms, shapes, "x19f-gate-xm"), n_layers, n_heads)
    m, lo, hi = paired_ci(gr - gp, rng)
    res["planted_f3"] = {"median": m, "ci": [lo, hi], "label": label_f3(lo, hi)}
    nulls = [label_f1(float(np.median(g_all(W, random_like(norms, shapes, f"x19f-null-{k}"), n_layers, n_heads))), rm)
             for k in range(N_NULL)]
    res["null_not_separated"] = int(sum(x == "not separated" for x in nulls))
    res["pass"] = bool(res["planted_f1"] == "toward the turn"
                       and res["planted_f3"]["label"] == "the excess-carrying m pushes further toward the turn"
                       and res["null_not_separated"] >= 8)
    write_record(out / "gate.json", res, require=(("known",),))
    print(json.dumps(res, indent=1))
    return 0 if res["pass"] else 2


def read(a) -> int:
    out = Path(a.out)
    g = json.loads((out / "gate.json").read_text()) if (out / "gate.json").exists() else None
    if not g or not g.get("pass") or g.get("code") != code_sha():
        raise Refused("no passed gate from this code: run `gate` first")
    W = _weights(256)
    n_layers, n_heads = _shape(W)
    U, sha = build(n_layers)
    # the read runs only on the states and weights the gate calibrated on (CodeRabbit on #485)
    if g.get("state_sha256_12") != sha or g.get("weights_sha256_12") != weights_sha(W):
        raise Refused("the gate was calibrated on other states or weights: run `gate` again")
    if g.get("geometry") != geometry(W):                     # config.json is not in the weights' hash (CodeRabbit on #486)
        raise Refused(f"the gate's head geometry {g.get('geometry')} is not this one's {geometry(W)}")
    keys = attn_keys(n_layers)
    norms = {k: float(np.linalg.norm(U["OWN"][k])) for k in keys}
    shapes = {k: W[k].shape for k in keys}
    rm = rand_meds(W, norms, shapes, n_layers, n_heads, "rand", N_RAND)
    rng = np.random.default_rng(SEED + 1)
    G = {k: g_all(W, u, n_layers, n_heads) for k, u in U.items()}
    r256 = rho_all(W, n_layers, n_heads)
    r1000 = rho_all(_weights(1000), n_layers, n_heads)
    r512 = rho_all(_weights(512), n_layers, n_heads)
    res = {"code": code_sha(), "gate": "pass", "state_sha256_12": sha, "random_medians": rm.tolist()}
    res["f1"] = {k: {"median": float(np.median(v)), "label": label_f1(float(np.median(v)), rm)} for k, v in G.items()}
    r, p = spearman_perm(G["OWN"], r1000 - r256, rng)
    res["f2"] = {"r": r, "p": p, "label": label_f2(r, p)}
    r5, p5 = spearman_perm(G["OWN"], r512 - r256, rng)
    res["f2_512_beside"] = {"r": r5, "p": p5}
    m, lo, hi = paired_ci(G["XM"] - G["OWN"], rng)
    res["f3"] = {"median": m, "ci": [lo, hi], "label": label_f3(lo, hi)}
    res["reading"] = reading_f(res["f1"]["OWN"]["label"], res["f3"]["label"])
    S = {"OWN": 1.0, "XV": 0.86, "XM": 0.06, "XA": 0.09, "XF": 0.19, "XG": 0.59}
    res["beside"] = {
        "rank_by_median_g": sorted(G, key=lambda k: float(np.median(G[k]))),
        "S_of_E": S,
        "per_layer_median_OWN": np.median(G["OWN"], 1).tolist(),
        "per_layer_median_XM": np.median(G["XM"], 1).tolist(),
        "rho_median": {"256": float(np.median(r256)), "512": float(np.median(r512)), "1000": float(np.median(r1000))},
        "e2_change_one_update": {}}
    e0 = e2_all(W, n_layers, n_heads)
    for k, u in U.items():
        W1 = dict(W)
        for kk in keys:
            W1[kk] = W[kk] + ETA * u[kk]
        res["beside"]["e2_change_one_update"][k] = float(np.median(e2_all(W1, n_layers, n_heads) - e0))
    write_record(out / "reading.json", res, require=(("random_medians",),))
    print(json.dumps(res, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gate", "read"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    return {"gate": gate, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
