"""C8′ (c) beside, post hoc (the user's 2026-12-20 request: "visualize the eigenvalues ... and which heads they're attached
to"): the top K eigenpairs, not only the top one, of U2's operator at C8′ (c)'s seven states on its three batches.
Description, tier 1 at most; no reading, no rule. U2's instrument (`c8_sharp`: operator, preconditioner, batches) unchanged;
the iteration is Lanczos with full reorthogonalisation at a fixed length (U2's keeps three vectors and stops at the top).

    METS_DATA=<main>/data python -m trackC_writeup.c8p_c_spec run     # GPU + ≈ 20 GB RAM, ≈ 1.5–2 h
    METS_DATA=<main>/data python -m trackC_writeup.c8p_c_spec embed   # CPU: PCA / t-SNE / UMAP coordinates

Per state × batch: the top K Ritz values (λ_P, over 38/η), each Ritz vector's Ritz bound, its mass by block (each head's
Q, K, V rows and O columns, each MLP, embed_in (+ its top rows), embed_out, layernorms, attention's output bias), a
CountSketch of the vector (sign-free cosines across states), and the exact |cosine| between batches' vectors.
Known answers: the top Ritz value equals U2's M0 (batch A), `c8p_c_next32`'s (batch B) and C8′ (c)'s M3 (A ∪ B).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np

from core.records import write_record
from trackA_force.a1a import REPO
from trackC_writeup import c8_sharp as cs
from trackC_writeup import c8_sharp_rules as sr
from trackC_writeup import c8_train as t8
from trackC_writeup import c8p_c as c

OUT = c.OUT.parent / "2026-12-20-spec"
M_STEPS = 40                 # Lanczos length (placed: RAM, 40 × 70.4M fp32 = 11.3 GB on CPU)
K = 12                       # Ritz pairs kept
SKETCH_D = 1 << 15           # CountSketch width; |cos| error ≈ 1/√D ≈ 0.006 for spread vectors
SKETCH_SEED = 20261220
KNOWN_TOL = 5e-3             # top Ritz value against the published top (their Lanczos stops at 1e-3 changes)
BATCHES = ("A", "B", "AB")   # rows 0–32 (U2's), 32–64, 0–64


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8p_c_spec.py").read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- pure (tested)


def lanczos_full(op: Callable, n: int, m: int, seed: int, device="cpu") -> Tuple[np.ndarray, np.ndarray, float, "object"]:
    """m steps of Lanczos on the symmetric flat ``op`` from a seeded Gaussian, with two passes of full
    reorthogonalisation against the stored basis (CPU, fp32). Returns (Ritz values ascending, T's eigenvectors,
    β_m, Q) so a Ritz vector is Q.T @ s and its residual bound is |β_m s[-1]|."""
    import torch
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(n, generator=g, dtype=torch.float32)
    v = (v / v.norm()).to(device)
    Q = torch.empty((m, n), dtype=torch.float32)
    al, be = [], []
    beta, v_prev = 0.0, None
    for j in range(m):
        Q[j] = v.cpu()
        w = op(v)
        alpha = float(w @ v)
        w = w - alpha * v
        if v_prev is not None:
            w = w - beta * v_prev
        wc = w.cpu()
        for _ in range(2):
            coef = Q[:j + 1] @ wc
            wc -= Q[:j + 1].T @ coef
        al.append(alpha)
        beta = float(wc.norm())
        if j < m - 1:
            be.append(beta)
            v_prev, v = v, (wc / beta).to(device)
    T = np.diag(al) + np.diag(be, 1) + np.diag(be, -1)
    th, S = np.linalg.eigh(T)
    return th, S, beta, Q


def profile(u: np.ndarray, names: List[str], shapes: List[Tuple[int, ...]], n_heads: int, top_rows: int = 5) -> Dict:
    """Mass (sum of squares; sums to 1 for a unit u) by block. Heads: Q, K, V rows of query_key_value (laid out
    heads × 3 × head_dim) and O = dense's input columns (heads × head_dim)."""
    res: Dict[str, float] = {}
    heads: Dict[str, List[float]] = {}
    rows: List[Tuple[int, float]] = []
    off = 0
    for nm, sh in zip(names, shapes):
        size = int(np.prod(sh))
        x = u[off:off + size].reshape(sh).astype(np.float64)
        off += size
        if "embed_in" in nm:
            r = (x ** 2).sum(1)
            res["embed_in"] = res.get("embed_in", 0.0) + float(r.sum())
            idx = np.argsort(r)[::-1][:top_rows]
            rows = [(int(i), float(r[i])) for i in idx]
            continue
        if ".layers." in nm:
            layer = int(nm.split(".layers.")[1].split(".")[0])
            if "query_key_value" in nm:
                hd = sh[0] // (3 * n_heads)
                xm = (x ** 2).reshape(n_heads, 3, hd, -1).sum(axis=(2, 3)) if x.ndim == 2 else (x ** 2).reshape(n_heads, 3, hd).sum(2)
                for h in range(n_heads):
                    hv = heads.setdefault(f"L{layer}H{h}", [0.0, 0.0, 0.0, 0.0])
                    for q in range(3):
                        hv[q] += float(xm[h, q])
                continue
            if "attention.dense.weight" in nm:
                hd = sh[1] // n_heads
                xm = (x ** 2).reshape(sh[0], n_heads, hd).sum(axis=(0, 2))
                for h in range(n_heads):
                    heads.setdefault(f"L{layer}H{h}", [0.0, 0.0, 0.0, 0.0])[3] += float(xm[h])
                continue
            if "attention.dense.bias" in nm:
                key = f"L{layer} attn bias"
            elif ".mlp." in nm:
                key = f"L{layer} MLP"
            else:
                key = "layernorm"
            res[key] = res.get(key, 0.0) + float((x ** 2).sum())
            continue
        key = "embed_out" if "embed_out" in nm else "layernorm"
        res[key] = res.get(key, 0.0) + float((x ** 2).sum())
    for k, v in heads.items():
        res[k] = sum(v)
    return {"blocks": res, "heads_qkvo": heads, "embed_in_top_rows": rows}


def sketch_index(n: int, d: int = SKETCH_D, seed: int = SKETCH_SEED):
    import torch
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, d, (n,), generator=g)
    sgn = torch.randint(0, 2, (n,), generator=g, dtype=torch.int8).float() * 2 - 1
    return idx, sgn


def sketch(u, idx, sgn, d: int = SKETCH_D):
    import torch
    return torch.zeros(d, dtype=torch.float32).index_add_(0, idx, u * sgn)


# ---------------------------------------------------------------- GPU


def _published() -> Dict[Tuple[str, str], float]:
    """The tops this run must reproduce: U2's M0 (A), next32's (B), C8′ (c)'s M3 (AB)."""
    pub = {}
    u2 = {(r["arm"], r["step"]): r["mu"] for r in map(json.loads, c.U2_LAM.read_text().splitlines()) if r.get("what") == "pre"}
    nx = json.loads((c.OUT / "beside_next32.json").read_text())["states"]
    for arm, step in c.STATES:
        pub[(f"{arm} {step}", "A")] = u2[(arm, step)]
        pub[(f"{arm} {step}", "B")] = nx[f"{arm} {step}"]["mu"]
        pub[(f"{arm} {step}", "AB")] = json.loads((c.OUT / f"{arm}_{step}.json").read_text())["M3"]["mu"]
    return pub


def run(out: Path) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c4_train as ct
    torch_, device = ct._torch()
    out.mkdir(parents=True, exist_ok=True)
    pub = _published()
    x64, _ = cs.held_batch(device, c.BIG_ROWS)
    xs = {"A": x64[:32].contiguous(), "B": x64[32:].contiguous(), "AB": x64}
    hashes = {k: hashlib.sha256(np.ascontiguousarray(v.cpu().numpy()).tobytes()).hexdigest()[:12] for k, v in xs.items()}
    idx = sgn = None
    for arm, step in c.STATES:
        f = out / f"{arm}_{step}.json"
        if f.exists():
            continue
        t0 = time.time()
        m = cr.load_local(ct.ckpt_dir(c.ROOT, arm, step), device)
        for p in m.parameters():
            p.requires_grad_(True)
        names = [n for n, _ in m.named_parameters()]
        shapes = [tuple(p.shape) for _, p in m.named_parameters()]
        sizes = [int(np.prod(s)) for s in shapes]
        n = sum(sizes)
        if idx is None:
            idx, sgn = sketch_index(n)
        d, k, masked = cs.precond_d(m, t8.v_path(c.ROOT, arm, step))
        dflat = torch.cat([t.flatten() for t in d])
        rec = {"arm": arm, "step": step, "opt_step": k, "masked_v0": masked, "batches": {}, "batch_sha12": hashes,
               "M": M_STEPS, "K": K, "threshold": sr.THRESH, "post_hoc": True}
        U = {}
        sk = []
        for b in BATCHES:
            op_l, params = cs.hvp_fn(m, xs[b])

            def op(vf, op_l=op_l):
                vv = vf * dflat
                parts = [t.view(s) for t, s in zip(torch.split(vv, sizes), shapes)]
                return torch.cat([h.flatten() for h in op_l(parts)]) * dflat
            tb = time.time()
            th, S, beta_m, Q = lanczos_full(op, n, M_STEPS, sr.SEED, device)
            order = np.argsort(th)[::-1][:K]
            Sk = torch.from_numpy(S[:, order].astype(np.float32))
            Uk = Sk.T @ Q                                    # K × n, CPU
            del Q
            Uk /= Uk.norm(dim=1, keepdim=True)
            pairs = []
            for i, j in enumerate(order):
                u = Uk[i]
                pr = profile(u.numpy(), names, shapes, m.config.num_attention_heads)
                pairs.append({"rank": i, "lam": float(th[j]), "over_thresh": float(th[j]) / sr.THRESH,
                              "ritz_bound_rel": abs(beta_m * float(S[-1, j])) / abs(float(th[j])), **pr})
                sk.append(sketch(u, idx, sgn).numpy())
            top = float(th[order[0]])
            ref = pub[(f"{arm} {step}", b)]
            rec["batches"][b] = {"pairs": pairs, "bottom_ritz": float(th[0]), "beta_m": beta_m,
                                 "known_top": {"got": top, "published": ref, "rel": abs(top - ref) / abs(ref)},
                                 "seconds": round(time.time() - tb, 1)}
            U[b] = Uk.half()
            print(json.dumps({"state": f"{arm} {step}", "batch": b, "top_over": round(top / sr.THRESH, 2),
                              "known_rel": round(abs(top - ref) / abs(ref), 5),
                              "over": [round(p["over_thresh"], 2) for p in pairs],
                              "bound": [round(p["ritz_bound_rel"], 3) for p in pairs], "s": rec["batches"][b]["seconds"]}),
                  flush=True)
            del params, op_l
            torch.cuda.empty_cache()
        rec["abs_cos"] = {f"{a}-{b}": (U[a].float() @ U[b].float().T).abs().numpy().round(4).tolist()
                          for a, b in (("A", "B"), ("A", "AB"), ("B", "AB"))}
        np.save(out / f"{arm}_{step}_sketch.npy", np.stack(sk).astype(np.float32))
        rec["sketch"] = {"file": f"{arm}_{step}_sketch.npy", "rows": "A 0..K-1, B 0..K-1, AB 0..K-1", "D": SKETCH_D,
                         "seed": SKETCH_SEED}
        rec["code"] = code_sha()
        rec["c8_sharp"] = cs.code_sha()
        rec["seconds"] = round(time.time() - t0, 1)
        write_record(f, rec, require=(("batches",),))
        del m, d, dflat, U
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- embed (CPU)


def embed(out: Path, bound_max: float = 0.05) -> Dict:
    """Coordinates for the artifact. Points: every Ritz pair at every state × batch. Two inputs:
    'where' = the block-mass profile (Hellinger: √mass, Euclidean); 'direction' = the sketched vector, distance
    1 − |cos| (eigenvectors have no sign). PCA on 'direction' is kernel PCA on |cos| (sign-free)."""
    from sklearn.decomposition import PCA, KernelPCA
    from sklearn.manifold import TSNE
    import umap
    recs = [json.loads((out / f"{a}_{s}.json").read_text()) for a, s in c.STATES]
    pts, prof, sks = [], [], []
    keys = sorted({k for r in recs for b in BATCHES for p in r["batches"][b]["pairs"] for k in p["blocks"]})
    for r in recs:
        S = np.load(out / r["sketch"]["file"])
        i = 0
        for b in BATCHES:
            for p in r["batches"][b]["pairs"]:
                bl = p["blocks"]
                tot = sum(bl.values())
                prof.append([bl.get(k, 0.0) / tot for k in keys])
                sks.append(S[i] / np.linalg.norm(S[i]))
                i += 1
                lead = max(bl, key=bl.get)
                pts.append({"state": f"{r['arm']} {r['step']}", "batch": b, "rank": p["rank"],
                            "over": p["over_thresh"], "bound": p["ritz_bound_rel"], "converged": p["ritz_bound_rel"] <= bound_max,
                            "lead": lead, "lead_mass": bl[lead] / tot,
                            "group": _group(lead), "rows": p["embed_in_top_rows"][:3]})
    P = np.sqrt(np.asarray(prof))
    G = np.abs(np.asarray(sks) @ np.asarray(sks).T)
    Dm = np.clip(1 - G, 0, None)
    np.fill_diagonal(Dm, 0)
    coords = {
        "where": {"pca": PCA(2, random_state=0).fit_transform(P),
                  "tsne": TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(P),
                  "umap": umap.UMAP(n_neighbors=15, min_dist=0.2, random_state=0).fit_transform(P)},
        "direction": {"pca": KernelPCA(2, kernel="precomputed").fit_transform(G),
                      "tsne": TSNE(2, metric="precomputed", init="random", perplexity=30, random_state=0).fit_transform(Dm),
                      "umap": umap.UMAP(n_neighbors=15, min_dist=0.2, metric="precomputed", random_state=0).fit_transform(Dm)},
    }
    pca = PCA(5, random_state=0).fit(P)
    res = {"keys": keys, "points": pts, "code": code_sha(), "bound_max": bound_max,
           "coords": {k: {m: np.round(v, 4).tolist() for m, v in d.items()} for k, d in coords.items()},
           "where_pca_var": pca.explained_variance_ratio_.round(4).tolist(),
           "where_pca_loadings": {f"PC{i + 1}": sorted(zip(keys, pca.components_[i].round(3).tolist()),
                                                       key=lambda t: -abs(t[1]))[:6] for i in range(2)},
           "abs_cos": {f"{r['arm']} {r['step']}": r["abs_cos"] for r in recs}}
    write_record(out / "embed.json", res, require=(("points",),))
    print(json.dumps({"n": len(pts), "converged": sum(p["converged"] for p in pts), "var": res["where_pca_var"]}))
    return res


def _group(lead: str) -> str:
    if lead.startswith("L") and "H" in lead:
        return "head"
    if "MLP" in lead:
        return "mlp"
    return lead if lead in ("embed_in", "embed_out", "layernorm") else "attn bias"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "embed"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    (run if a.cmd == "run" else embed)(Path(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
