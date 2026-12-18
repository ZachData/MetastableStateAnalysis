"""X20f (thread X21): where the transport block's write goes (`design-X21.md` "X20f", frozen before any output).

    METS_DATA=<main>/data HF_HOME=… python -m trackC_writeup.x21f run    # weights only; the null on the GPU
    METS_DATA=<main>/data python -m trackC_writeup.x21f read

For each of the four 7d members (L5H2, L7H8, L12H5, L8H6) at steps 1000 and 4000 of pythia-410m seed 0, in S2's frame
(`s2.head_frame`): the transport block T = K − P_R K (R = col(Cq)) written as W_T = Q T. Per later head g its value,
key and query read spaces (col(Π diag(γ_g) W_*,gᵀ)) take a share ‖U_Sᵀ W_T‖² / ‖T‖² (k/(d − 1) for an isotropic write);
each later MLP and the unembedding a read gain (1 isotropic). The null writes the same T through a Haar-random centred
frame (2000 draws, float32 on the GPU). Beside: the re-read block's and the whole K's shares, and every other head of the
members' layers (analytic null mean). Tier 1, description.

NUMERICS: real shares and gains float64 on the CPU; the null float32 on the GPU (a percentile of 2000 draws, not a
known answer).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.records import write_record

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("METS_DATA", REPO / "data"))
OUT = DATA / "trackC" / "x21" / "2026-12-18-f"
RUN = "pythia-410m"
STEPS = (1000, 4000)
N_NULL = 2000
P_RECV = 0.999                              # placed (design): a reader receives above the null's 99.9th percentile
MOST = 3                                    # placed (design): the thread's outcome needs ≥ 3 of 4 members
K_TOL = 1e-10                               # placed (design): K1, K2 relative
CLASSES = ("value", "key", "query", "mlp", "unembed")


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/x21f.py").read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- pure parts (tested)

def centre(X: np.ndarray) -> np.ndarray:
    """Π X: each column's mean over the d rows removed."""
    return X - X.mean(axis=0, keepdims=True)


def blocks(f: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """(T, K_in): the transport and re-read blocks of K in the core coordinates (X20d's `split`)."""
    Ur, _ = np.linalg.qr(f["Cq"])
    K_in = Ur @ (Ur.T @ f["K"])
    return f["K"] - K_in, K_in


def read_basis(W_rows: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Orthonormal basis (d × k) of col(Π diag(γ) W_rowsᵀ), W_rows (k × d)."""
    return np.linalg.qr(centre(gamma[:, None] * W_rows.T))[0]


def share(U: np.ndarray, W: np.ndarray) -> float:
    return float(np.sum((U.T @ W) ** 2) / max(np.sum(W ** 2), 1e-300))


def gain(A: np.ndarray, W: np.ndarray) -> float:
    """‖A W‖² / (‖W‖² · ‖A Π‖² / (d − 1)) for A (m × d) already including diag(γ); W centred (d × r)."""
    d = A.shape[1]
    Ac = A - A.mean(axis=1, keepdims=True)                 # A Π
    num = float(np.sum((Ac @ W) ** 2)) / max(float(np.sum(W ** 2)), 1e-300)
    return num / (float(np.sum(Ac ** 2)) / (d - 1))


def member_reading(excess: Dict[str, float], recv: Dict[str, int]) -> str:
    """The class with the largest excess, if it has ≥ 1 receiving reader; else not routed."""
    best = max(CLASSES, key=lambda c: excess[c])
    return f"routed to {best}" if recv[best] >= 1 and excess[best] > 0 else "not routed beyond a random write"


def outcome(readings: Sequence[str]) -> str:
    from collections import Counter
    c = Counter(readings).most_common(1)[0]
    return c[0] if c[1] >= MOST else "mixed"


# ---------------------------------------------------------------- the model's readers

def _model(step: int):
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup.c4_read import load_local
    from trackC_writeup.x20a import _snapshot
    from trackC_writeup.x19p_nn import weights_sha
    src = _snapshot(RUN, step)
    return load_local(src, "cpu"), weights_sha(src)


def readers(model) -> Dict:
    """Per layer: head read bases {value, key, query} (lists of d × k), the MLP's A = W_in diag(γ₂), and the
    unembedding's A = W_U diag(γ_f); per layer the head factors (O, V) and γ₁ for the frames."""
    from core.pythia_weights import split_qkv_from_layer
    from trackC_writeup.x19a import head_factors
    H = model.config.num_attention_heads
    out = {"heads": [], "mlp": [], "frames": []}
    for layer in model.gpt_neox.layers:
        q = split_qkv_from_layer(layer)
        dh = q["_geometry"]["head_size"]
        g1 = layer.input_layernorm.weight.detach().double().numpy()
        Qw, Kw, Vw = (np.asarray(q[k], np.float64) for k in ("Q", "K", "V"))
        out["heads"].append({"value": [read_basis(Vw[h * dh:(h + 1) * dh], g1) for h in range(H)],
                             "key": [read_basis(Kw[h * dh:(h + 1) * dh], g1) for h in range(H)],
                             "query": [read_basis(Qw[h * dh:(h + 1) * dh], g1) for h in range(H)]})
        g2 = layer.post_attention_layernorm.weight.detach().double().numpy()
        out["mlp"].append(layer.mlp.dense_h_to_4h.weight.detach().double().numpy() * g2[None, :])
        hf, gam = head_factors(layer, H)
        out["frames"].append((hf, gam))
    gf = model.gpt_neox.final_layer_norm.weight.detach().double().numpy()
    out["unembed"] = model.embed_out.weight.detach().double().numpy() * gf[None, :]
    return out


def frame_of(rd: Dict, l: int, h: int) -> Dict[str, np.ndarray]:
    from trackS_subspace.s2 import head_frame
    (O, V), gam = rd["frames"][l][0][h], rd["frames"][l][1]
    return head_frame(O, V, gam)


def real_stats(rd: Dict, l: int, W: np.ndarray) -> Dict:
    """Shares for every later head's three reads, gains for every later MLP and the unembedding."""
    L = len(rd["heads"])
    sh = {c: [[share(U, W) for U in rd["heads"][m][c]] for m in range(l + 1, L)] for c in ("value", "key", "query")}
    gn = {"mlp": [gain(rd["mlp"][m], W) for m in range(l + 1, L)], "unembed": [gain(rd["unembed"], W)]}
    return {"share": sh, "gain": gn}


def null_stats(rd: Dict, l: int, T: np.ndarray, seed: int, n: int = N_NULL) -> Dict:
    """Per reader the null's mean and P_RECV quantile, for T written through Haar-random centred frames (GPU)."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    L, d = len(rd["heads"]), rd["unembed"].shape[1]
    g = torch.Generator(device=dev).manual_seed(seed % (2 ** 63))
    Tt = torch.as_tensor(T, dtype=torch.float32, device=dev)
    nT = float(np.sum(T ** 2))
    out = {}
    for c in ("value", "key", "query"):
        Ub = torch.as_tensor(np.concatenate([U for m in range(l + 1, L) for U in rd["heads"][m][c]], 1),
                             dtype=torch.float32, device=dev)                       # d × (n_readers · k)
        k = rd["heads"][l + 1][c][0].shape[1]
        acc = []
        for s in range(0, n, 50):
            b = min(50, n - s)
            Z = torch.randn(b, d, T.shape[0], generator=g, device=dev)
            Z = Z - Z.mean(1, keepdim=True)
            Qr = torch.linalg.qr(Z)[0]                                                # b × d × 2k
            P = torch.einsum("dr,bds->brs", Ub, Qr) @ Tt                              # b × (n·k) × 2k
            acc.append((P ** 2).reshape(b, -1, k, T.shape[1]).sum((-1, -2)) / nT)     # b × n_readers
        x = torch.cat(acc).cpu().numpy()
        out[c] = {"mean": x.mean(0).tolist(), "q": np.quantile(x, P_RECV, axis=0).tolist()}
    for c, As in (("mlp", [rd["mlp"][m] for m in range(l + 1, L)]), ("unembed", [rd["unembed"]])):
        means, qs = [], []
        for A in As:
            Ac = A - A.mean(axis=1, keepdims=True)
            G = torch.as_tensor(Ac.T @ Ac, dtype=torch.float32, device=dev)
            den = float(np.sum(Ac ** 2)) / (d - 1)
            vals = []
            for s in range(0, n, 100):
                b = min(100, n - s)
                Z = torch.randn(b, d, T.shape[0], generator=g, device=dev)
                Z = Z - Z.mean(1, keepdim=True)
                W = torch.linalg.qr(Z)[0] @ Tt                                         # b × d × 2k
                vals.append(((W * (G @ W)).sum((1, 2)) / nT / den).cpu().numpy())
            v = np.concatenate(vals)
            means.append(float(v.mean()))
            qs.append(float(np.quantile(v, P_RECV)))
        out[c] = {"mean": means, "q": qs}
    return out


def summarise(real: Dict, null: Dict, k: int, d: int) -> Dict:
    """Per class: the excess over the null mean (shares: analytic k/(d − 1); gains: 1), receiving readers."""
    ex, recv, top = {}, {}, []
    for c in ("value", "key", "query"):
        s = np.asarray(real["share"][c], float).ravel()
        ex[c] = float(np.sum(s - k / (d - 1)))
        if null is not None:
            q = np.asarray(null[c]["q"])
            recv[c] = int(np.sum(s > q))
            top += [(c, i, float(s[i]), float(q[i])) for i in np.nonzero(s > q)[0]]
    for c in ("mlp", "unembed"):
        v = np.asarray(real["gain"][c], float)
        ex[c] = float(np.sum(v - 1))
        if null is not None:
            q = np.asarray(null[c]["q"])
            recv[c] = int(np.sum(v > q))
            top += [(c, i, float(v[i]), float(q[i])) for i in np.nonzero(v > q)[0]]
    return {"excess": ex, "receiving": recv if null is not None else None,
            "top": sorted(top, key=lambda t: -t[2] / max(t[3], 1e-12))[:12]}


def known_answers(f: Dict, T: np.ndarray, K_in: np.ndarray) -> Dict:
    Q = f["Q"]
    W_T = Q @ T
    k1a = abs(np.linalg.norm(W_T) - np.linalg.norm(T)) / np.linalg.norm(T)
    k1b = np.linalg.norm(W_T + Q @ K_in - Q @ f["K"]) / np.linalg.norm(f["K"])
    U, sv, _ = np.linalg.svd(W_T, full_matrices=False)
    k = 64
    k2a = abs(share(U[:, :k], W_T) - float(np.sum(sv[:k] ** 2) / np.sum(sv ** 2)))
    R = centre(np.random.default_rng(0).standard_normal((Q.shape[0], 8)))
    R = R - U @ (U.T @ R)
    k2b = share(np.linalg.qr(R)[0], W_T)
    bad = {n: v for n, v in (("K1_norm", k1a), ("K1_sum", k1b), ("K2_top", k2a), ("K2_perp", k2b)) if v > K_TOL}
    if bad:
        raise Refused(f"known answers fail: {bad}")
    return {"K1_norm": k1a, "K1_sum": k1b, "K2_top": k2a, "K2_perp": k2b}


# ---------------------------------------------------------------- commands

def run(a) -> int:
    from trackB_circuit.b2a import parse_head, seed_for
    from trackS_subspace.s2 import G2_MEMBERS
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    members = [parse_head(m) for m in G2_MEMBERS[:4]]
    for step in STEPS:
        f_out = out / f"step{step}.json"
        if f_out.exists():
            continue
        t0 = time.time()
        model, wsha = _model(step)
        rd = readers(model)
        del model
        d = rd["unembed"].shape[1]
        k = rd["heads"][0]["value"][0].shape[1]
        rec = {"step": step, "code": code_sha(), "weights_sha256": wsha, "members": {}, "reference": {}}
        k3 = []
        for (l, h) in members:
            f = frame_of(rd, l, h)
            T, K_in = blocks(f)
            ka = known_answers(f, T, K_in)
            W_T, W_in, W_K = f["Q"] @ T, f["Q"] @ K_in, f["Q"] @ f["K"]
            null = null_stats(rd, l, T, seed_for("X21", "f", f"L{l}H{h}", step))
            m3 = float(np.mean(null["value"]["mean"]))
            k3.append(abs(m3 - k / (d - 1)) / (k / (d - 1)))
            res = {"layer": l, "head": h, "known": ka, "energy_share_transport": float(np.sum(T ** 2) / np.sum(f["K"] ** 2))}
            for name, W, nl in (("transport", W_T, null), ("reread", W_in, None), ("whole", W_K, None)):
                r = real_stats(rd, l, W)
                res[name] = {"real": r, "summary": summarise(r, nl, k, d)}
            res["null"] = null
            res["reading"] = member_reading(res["transport"]["summary"]["excess"], res["transport"]["summary"]["receiving"])
            rec["members"][f"L{l}H{h}"] = res
            print(f"step {step} L{l}H{h}: {res['reading']}; excess " + json.dumps(
                {c: round(v, 3) for c, v in res["transport"]["summary"]["excess"].items()}) + "; receiving "
                + json.dumps(res["transport"]["summary"]["receiving"]), flush=True)
        if max(k3) > 0.02:
            raise Refused(f"K3: the null's mean value share is off k/(d − 1) by {max(k3):.3f} relative")
        rec["K3_max_rel"] = max(k3)
        for l in sorted({l for l, _ in members}):
            for h in range(len(rd["heads"][l]["value"])):
                if (l, h) in members:
                    continue
                T, _ = blocks(frame_of(rd, l, h))
                W = frame_of(rd, l, h)["Q"] @ T
                rec["reference"][f"L{l}H{h}"] = summarise(real_stats(rd, l, W), None, k, d)["excess"]
        rec["readings"] = {m: v["reading"] for m, v in rec["members"].items()}
        rec["outcome"] = outcome(list(rec["readings"].values()))
        rec["populated"] = [v["transport"]["summary"]["excess"]["value"] for v in rec["members"].values()]
        write_record(f_out, rec, require=["populated"], indent=None)
        print(f"step {step}: outcome {rec['outcome']} ({time.time() - t0:.0f} s)", flush=True)
    return 0


def read(a) -> int:
    out = Path(a.out)
    res = {"code": code_sha(), "design": "trackC_writeup/design-X21.md \"X20f\"", "steps": {}}
    for step in STEPS:
        r = json.loads((out / f"step{step}.json").read_text())
        if r["code"] != code_sha():
            raise Refused(f"step {step} written by {r['code']}")
        ref = r["reference"]
        rank = {}
        for m, v in r["members"].items():
            l = v["layer"]
            peers = [x for k_, x in ref.items() if k_.startswith(f"L{l}H")]
            rank[m] = {c: float(np.mean([p[c] < v["transport"]["summary"]["excess"][c] for p in peers])) for c in CLASSES}
        res["steps"][str(step)] = {"outcome": r["outcome"], "readings": r["readings"],
                                   "excess": {m: v["transport"]["summary"]["excess"] for m, v in r["members"].items()},
                                   "beside_reread_excess": {m: v["reread"]["summary"]["excess"] for m, v in r["members"].items()},
                                   "receiving": {m: v["transport"]["summary"]["receiving"] for m, v in r["members"].items()},
                                   "top_receivers": {m: v["transport"]["summary"]["top"] for m, v in r["members"].items()},
                                   "beside_rank_among_layer_peers": rank,
                                   "energy_share_transport": {m: v["energy_share_transport"] for m, v in r["members"].items()}}
    res["n_steps"] = len(res["steps"])
    write_record(out / "readings.json", res, require=["n_steps"])
    for s, x in res["steps"].items():
        print(f"step {s}: OUTCOME {x['outcome']}; " + json.dumps(x["readings"]))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    return {"run": run, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
