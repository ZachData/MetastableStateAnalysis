"""X19a′: H1′, the top PC against other data directions (`design-X19p.md` "X19a′", frozen before any output).

    METS_DATA=<main>/data HF_HOME=… python -m trackC_writeup.x19p_pc pass    # GPU, resumable
    METS_DATA=<main>/data python -m trackC_writeup.x19p_pc gate              # planted heads on the real directions
    METS_DATA=<main>/data python -m trackC_writeup.x19p_pc read              # refuses without a passed gate

Per head and prompt, a(u) = <u, M~u> / ||M~u|| (X19a's, M~ = O V Gamma Pi) for the layer input's top 10 principal
directions, 32 single-token directions and X19a's 200 random directions; p = the share of the random a(v) <= a(u).
The rule: T_k (PC_k targeted), D (PC 1 against PCs 2-10), and the variance plant run through the same rule.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from core.records import write_record

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("METS_DATA", REPO / "data"))
OUT = DATA / "trackC" / "x19p" / "2026-12-17-pc"
X19A = DATA / "trackC" / "x19" / "2026-12-16-a"
U1 = DATA / "trackC" / "c10" / "2026-12-10-u1" / "e2"
RUNS = ("pythia-410m", "pythia-160m")
STEPS = (512, 1000, 2000)
CELL = ("pythia-410m", 1000)
K = 10
N_TOK = 32
T_FROM = 16                            # placed: token positions with at least 16 keys, as X19a
P_BAR = 0.10                           # X19a's (2) bar
N_BOOT = 5000
SEED = 20261217
A_TOL = 1e-6                           # placed: a(PC 1) against X19a's stored a_pc (same weights, prompts, device)


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/x19p_pc.py").read_bytes()).hexdigest()[:12]


def meas_sha() -> str:
    """The measurement's own code, x19a's shared helpers included (CodeRabbit on #486); records, gate and read all
    carry it, so a change to the measurement refuses old records while a reader-only edit does not."""
    import inspect
    from core import pythia_weights as pw
    from trackC_writeup import x19a
    fns = (p_of, token_positions, directions_of, one_prompt, head_a, known_a, x19a.cosine_write, x19a.eff_B,
           x19a.head_factors, x19a.directions, pw.split_qkv_from_layer)
    # the configuration as well as the code (CodeRabbit on #486, round 2): positions, sampling and directions
    conf = repr({"K": K, "N_TOK": N_TOK, "T_FROM": T_FROM, "SEED": SEED, "x19a": [x19a.N_DIR, x19a.SEED, x19a.T_MIN]})
    return hashlib.sha256(("\n".join(inspect.getsource(f) for f in fns) + conf).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- statistics (pure numpy; tested)


def p_of(a_u: np.ndarray, a_v: np.ndarray) -> np.ndarray:
    """Share of the random directions' a(v) at or below each a(u) (X19a's p)."""
    return (np.asarray(a_v)[None, :] <= np.asarray(a_u).reshape(-1)[:, None]).mean(1).reshape(np.shape(a_u))


def boot_median_ci_rows(X: np.ndarray, rng, n: int = N_BOOT) -> Tuple[float, float]:
    """Rows (heads) resampled, each row's columns (prompts) kept; the median over all cells."""
    X = np.asarray(X, float)
    idx = rng.integers(0, X.shape[0], size=(n, X.shape[0]))
    m = np.array([np.median(X[i]) for i in idx])
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def d_stat(a_pc: np.ndarray) -> np.ndarray:
    """a(PC 1) - median over k = 2..10 of a(PC k); a_pc (..., K)."""
    return a_pc[..., 0] - np.median(a_pc[..., 1:K], axis=-1)


def rule(p_pc: np.ndarray, a_pc: np.ndarray, rng) -> Dict:
    """p_pc, a_pc (heads, prompts, K) over the heads that count. T_k, D, and the label."""
    T, cis = [], []
    for k in range(K):
        lo, hi = boot_median_ci_rows(p_pc[:, :, k], rng)
        cis.append([lo, hi])
        T.append(bool(hi <= P_BAR))
    D = d_stat(a_pc)
    dlo, dhi = boot_median_ci_rows(D, rng)
    return {"T": T, "p_median": [float(np.median(p_pc[:, :, k])) for k in range(K)], "p_ci": cis,
            "D": {"median": float(np.median(D)), "ci": [dlo, dhi]}, "label": label(T, dhi)}


def label(T: Sequence[bool], d_hi: float) -> str:
    if not T[0]:
        return "PC 1 not targeted"
    n_rest = int(sum(T[1:K]))
    if d_hi < 0 and n_rest <= 2:
        return "PC 1 singled out"
    if n_rest >= 5:
        return "a data subspace"
    return "graded"


def qualifier(real: str, plant: str) -> str:
    return "as variance alone gives" if real == plant else "beyond variance"


def cos_parts(u: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """For M u = -beta x + y, the parts of a(u) as a function of beta: <u,x>, <u,y>, |x|^2, <x,y>, |y|^2 (columns)."""
    return np.stack([(u * x).sum(0), (u * y).sum(0), (x * x).sum(0), (x * y).sum(0), (y * y).sum(0)], -1)


def a_of_beta(parts: np.ndarray, beta: float) -> np.ndarray:
    ux, uy, xx, xy, yy = np.moveaxis(parts, -1, 0)
    num = -beta * ux + uy
    den = np.sqrt(np.maximum(beta * beta * xx - 2 * beta * xy + yy, 1e-300))
    return num / den


def match_beta(target: float, f, lo: float = 1e-6, hi: float = 1e6, it: int = 80) -> float:
    """Bisection in log beta for f(beta) = target, f decreasing in beta (the plant's median a(PC 1))."""
    a, b = np.log(lo), np.log(hi)
    if not (f(np.exp(a)) >= target >= f(np.exp(b))):
        raise Refused(f"the variance plant cannot reach a(PC 1) = {target:.4f} in [{lo}, {hi}]")
    for _ in range(it):
        m = 0.5 * (a + b)
        if f(np.exp(m)) > target:
            a = m
        else:
            b = m
    return float(np.exp(0.5 * (a + b)))


def gaussian_head(d: int, dh: int, rng) -> Tuple[np.ndarray, np.ndarray]:
    """A Gaussian rank-dh head A B with B centred (Pi) and ||A B||_F = 1."""
    A, B = rng.standard_normal((d, dh)), rng.standard_normal((dh, d))
    B -= B.mean(1, keepdims=True)
    return A / np.linalg.norm(A @ B), B


# ---------------------------------------------------------------- the pass (GPU)


def rec_path(out: Path, run: str, step: int) -> Path:
    return out / run / f"step{step}.npz"


def cov_path(out: Path) -> Path:
    return out / CELL[0] / f"step{CELL[1]}_svd.npz"


def token_positions(n: int, prompt_index: int) -> np.ndarray:
    rng = np.random.default_rng([SEED, prompt_index])
    return np.sort(rng.choice(np.arange(T_FROM, n), size=min(N_TOK, n - T_FROM), replace=False))


def directions_of(H):
    """H (n, d) one layer's input for one prompt (torch, float64): top-K PCs, variance shares, the full S and Vt,
    and the centred unit tokens C."""
    U = H / H.norm(dim=1, keepdim=True)
    C = (U - U.mean(0)).cpu().numpy()
    _, S, Vt = np.linalg.svd(C, full_matrices=False)
    return Vt[:K], (S[:K] ** 2) / (S ** 2).sum(), S, Vt, C


def one_prompt(model, tok, prompt: str, pi: int, device, keep_svd: bool):
    import torch
    from core.config import PROMPTS
    from trackA_force.a5_seeds import MAX_TOKENS
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    with torch.no_grad():   # as X19a: eager attention with attentions out, so the hidden states are X19a's
        o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True, output_attentions=True)
    L = len(o.attentions)
    n = int(enc["input_ids"].shape[1])
    pos = token_positions(n, pi)
    pcs, var, toks, svd = [], [], [], []
    for li in range(L):
        pc, vs, S, Vt, C = directions_of(o.hidden_states[li][0].double())
        t = C[pos]
        toks.append((t / np.linalg.norm(t, axis=1, keepdims=True)).T)
        pcs.append(pc)
        var.append(vs)
        if keep_svd:
            svd.append((S.astype(np.float32), Vt.astype(np.float32)))
    return np.array(pcs), np.array(var), np.array(toks), svd, n


def head_a(model, pcs: np.ndarray, toks: np.ndarray, Vr: np.ndarray) -> Dict[str, np.ndarray]:
    """a and p per (layer, head, prompt, direction). pcs (P, L, K, d), toks (P, L, d, N)."""
    from trackC_writeup.x19a import cosine_write, eff_B, head_factors
    L, H, P = model.config.num_hidden_layers, model.config.num_attention_heads, pcs.shape[0]
    a_pc = np.zeros((L, H, P, K))
    p_pc = np.zeros((L, H, P, K))
    p_tok = np.zeros((L, H, P, toks.shape[-1]))
    for li, layer in enumerate(model.gpt_neox.layers):
        heads, g = head_factors(layer, H)
        for h, (O, V) in enumerate(heads):
            Be = eff_B(V, g)
            av = cosine_write(O, Be, Vr)
            for p in range(P):
                ap = cosine_write(O, Be, pcs[p, li].T)
                at = cosine_write(O, Be, toks[p, li])
                a_pc[li, h, p] = ap
                p_pc[li, h, p] = p_of(ap, av)
                p_tok[li, h, p] = p_of(at, av)
    return {"a_pc": a_pc, "p_pc": p_pc, "p_tok": p_tok}


def known_a(run: str, step: int, a_pc: np.ndarray, p_pc: np.ndarray) -> Dict[str, float]:
    """The design's three known answers against X19a's records: a(PC 1), p(PC 1) and the turned-head set
    (p and the set added after CodeRabbit on #486; the first pass checked a only)."""
    r = json.loads((X19A / run / f"step{step}.json").read_text())
    err_a = float(np.abs(a_pc[..., 0] - np.asarray(r["a_pc"], float)).max())          # (L, H, P)
    err_p = float(np.abs(p_pc[..., 0] - np.asarray(r["p_pc"], float)).max())
    same_set = bool(np.array_equal(np.asarray(r["e2"], float) < 0.5, turned(run, step)))
    if err_a > A_TOL or err_p > A_TOL or not same_set:
        raise Refused(f"{run} {step}: against X19a, a(PC 1) {err_a:.2e}, p(PC 1) {err_p:.2e}, turned set equal {same_set}")
    return {"a_pc1_max_abs": err_a, "p_pc1_max_abs": err_p, "turned_set_equal": same_set}


def run_pass(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoTokenizer
    from trackA_force.a1a import V1
    from trackA_force.a5_seeds import TOKENIZER
    from trackC_writeup.c4_read import load_local
    from trackC_writeup.x19a import _snapshot, directions
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise SystemExit("refusing: no CUDA device")
    device = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_record(out / "plan.json", {"design": "trackC_writeup/design-X19p.md \"X19a′\"", "code": code_sha(), "meas": meas_sha(),
                 "runs": list(a.runs), "steps": list(STEPS), "prompts": list(V1), "k": K, "n_tok": N_TOK,
                 "dtype": "float32 forward, float64 statistics", "tf32": False,
                 "device": torch.cuda.get_device_name(0), "torch": torch.__version__}, require=["steps"])
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    for run in a.runs:
        (out / run).mkdir(exist_ok=True)
        for step in STEPS:
            f = rec_path(out, run, step)
            if f.exists():
                if _meas_of(np.load(f)) != meas_sha():
                    raise Refused(f"{f} was written by another measurement")
                continue
            t0 = time.time()
            model = load_local(_snapshot(run, step), device)
            keep = (run, step) == CELL
            pcs, var, toks, svds = [], [], [], []
            for pi, p in enumerate(V1):
                pc, vs, tk, svd, _ = one_prompt(model, tok, p, pi, device, keep)
                pcs.append(pc); var.append(vs); toks.append(tk); svds.append(svd)
            pcs, var, toks = np.array(pcs), np.array(var), np.array(toks)
            model = model.to("cpu")
            torch.cuda.empty_cache()
            hd = head_a(model, pcs, toks, directions(pcs.shape[-1]))
            ka = known_a(run, step, hd["a_pc"], hd["p_pc"])
            for k, x in hd.items():
                if x.size == 0 or not np.all(np.isfinite(x)):
                    raise Refused(f"{run} {step}: {k} empty or not finite")
            if keep:
                np.savez(cov_path(out), **{f"S_{p}_{l}": svds[p][l][0] for p in range(len(V1)) for l in range(len(svds[p]))},
                         **{f"Vt_{p}_{l}": svds[p][l][1] for p in range(len(V1)) for l in range(len(svds[p]))})
            np.savez_compressed(f, code=code_sha(), meas=meas_sha(), pcs=pcs, var=var, known=json.dumps(ka), **hd)
            del model
            print(json.dumps({"run": run, "step": step, "known_a": ka, "s": round(time.time() - t0, 1)}), flush=True)
    return 0


# ---------------------------------------------------------------- gate and read


def _meas_of(r) -> str:
    return str(r["meas"]) if "meas" in r.files else ""


def load_rec(out: Path, run: str, step: int):
    r = np.load(rec_path(out, run, step))
    if _meas_of(r) != meas_sha():
        raise Refused(f"{run} {step}: record not from this measurement ({meas_sha()})")
    return r


def turned(run: str, step: int) -> np.ndarray:
    e2 = np.asarray(json.loads((U1 / run / f"step{step}.json").read_text())["e2"], float)
    return e2 < 0.5                                      # (L, H)


def gate_inputs(out: Path) -> Dict[str, str]:
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:12] for f in (rec_path(out, *CELL), cov_path(out))}


def synthetic(pcs: np.ndarray, mask: np.ndarray, kind: str, rng, dh: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """a and p (heads, prompts, K) of one planted map per turned head, per prompt on that layer's own PCs."""
    from trackC_writeup.x19a import directions
    d = pcs.shape[-1]
    Vr = directions(d)
    rows_a, rows_p = [], []
    for li, h in zip(*np.nonzero(mask)):
        A, B = gaussian_head(d, dh, rng)
        ra, rp = [], []
        for p in range(pcs.shape[0]):
            P = pcs[p, li].T                                         # (d, K)
            def M(U):
                y = A @ (B @ U)
                if kind == "pc1":
                    y = y - P[:, :1] @ (P[:, :1].T @ U)
                elif kind == "sub":
                    y = y - P @ (P.T @ U) / np.sqrt(K)
                return y
            def a_of(U):
                W = M(U)
                return (U * W).sum(0) / np.maximum(np.linalg.norm(W, axis=0), 1e-300)
            ap = a_of(P)
            ra.append(ap)
            rp.append(p_of(ap, a_of(Vr)))
        rows_a.append(ra)
        rows_p.append(rp)
    return np.array(rows_a), np.array(rows_p)


def gate(a) -> int:
    out = Path(a.out)
    rng = np.random.default_rng(SEED + 1)
    r = load_rec(out, *CELL)
    mask = turned(*CELL)
    res = {"code": code_sha(), "meas": meas_sha(), "inputs": gate_inputs(out), "n_heads": int(mask.sum())}
    want = {"pc1": "PC 1 singled out", "sub": "a data subspace", "none": "PC 1 not targeted"}
    ok = {}
    for kind, lab in want.items():
        sa, sp = synthetic(r["pcs"], mask, kind, rng)
        rr = rule(sp, sa, rng)
        res[kind] = {"label": rr["label"], "T": rr["T"], "D": rr["D"]}
        ok[kind] = rr["label"] == lab
    res["parts"] = ok
    res["pass"] = bool(all(ok.values()))
    write_record(out / "gate.json", res, require=(("pc1",),))
    print(json.dumps(res, indent=1))
    return 0 if res["pass"] else 2


def plant(out: Path, r, mask: np.ndarray, target: float, rng) -> Dict:
    """The variance plant on the cell: M_g = -beta C^ + G per turned head and prompt; one beta for the cell."""
    from trackC_writeup.x19a import directions
    pcs = r["pcs"]
    d = pcs.shape[-1]
    Vr = directions(d)
    sv = np.load(cov_path(out))
    parts_pc, parts_r = [], []
    for li, h in zip(*np.nonzero(mask)):
        A, B = gaussian_head(d, 64, np.random.default_rng([SEED, 7, int(li), int(h)]))
        pp, pr = [], []
        for p in range(pcs.shape[0]):
            S, Vt = sv[f"S_{p}_{li}"].astype(float), sv[f"Vt_{p}_{li}"].astype(float)
            w = S ** 2
            nrm = np.sqrt((w ** 2).sum())
            def parts(U):
                x = Vt.T @ (w[:, None] * (Vt @ U)) / nrm
                return cos_parts(U, x, A @ (B @ U))
            pp.append(parts(pcs[p, li].T))
            pr.append(parts(Vr))
        parts_pc.append(pp)
        parts_r.append(pr)
    parts_pc, parts_r = np.array(parts_pc), np.array(parts_r)        # (heads, P, K|200, 5)
    f = lambda b: float(np.median(a_of_beta(parts_pc[:, :, 0], b)))
    beta = match_beta(target, f)
    a_pc = a_of_beta(parts_pc, beta)
    a_r = a_of_beta(parts_r, beta)
    p_pc = (a_r[:, :, None, :] <= a_pc[:, :, :, None]).mean(-1)
    rr = rule(p_pc, a_pc, rng)
    return {"beta": beta, "a_pc1_median": f(beta), **rr}


def read_cell(r, mask: np.ndarray, rng) -> Dict:
    sel = mask.ravel()
    L, H = mask.shape
    P = r["p_pc"].reshape(L * H, -1, K)[sel]
    A = r["a_pc"].reshape(L * H, -1, K)[sel]
    out = {"n": int(sel.sum()), **rule(P, A, rng)}
    out["a_median_by_k"] = [float(np.median(A[:, :, k])) for k in range(K)]
    # each layer's shares broadcast over its heads, then the same (head, prompt) population as A (CodeRabbit on #486)
    V = np.broadcast_to(np.transpose(r["var"], (1, 0, 2))[:, None], (L, H) + r["var"].shape[:1] + (K,))
    V = V.reshape(L * H, -1, K)[sel]
    out["var_share_median_by_k"] = [float(np.median(V[:, :, k])) for k in range(K)]
    from scipy.stats import spearmanr
    out["spearman_a_vs_k"] = float(spearmanr(np.arange(K), out["a_median_by_k"])[0])
    out["p_tok_median"] = float(np.median(r["p_tok"].reshape(L * H, *r["p_tok"].shape[2:])[sel]))
    return out


def read(a) -> int:
    out = Path(a.out)
    g = json.loads((out / "gate.json").read_text()) if (out / "gate.json").exists() else None
    if not g or not g.get("pass") or g.get("code") != code_sha() or g.get("meas") != meas_sha():
        raise Refused("no passed gate from this code and measurement: run `gate` first")
    if g.get("inputs") != gate_inputs(out):
        raise Refused("the gate was calibrated on other inputs: run `gate` again")
    rng = np.random.default_rng(SEED + 2)
    res = {"code": code_sha(), "meas": meas_sha(), "gate": "pass", "cells": {}}
    for run in RUNS:
        for step in STEPS:
            r = load_rec(out, run, step)
            res["cells"][f"{run} {step}"] = read_cell(r, turned(run, step), rng)
    c = res["cells"][f"{CELL[0]} {CELL[1]}"]
    r = load_rec(out, *CELL)
    mask = turned(*CELL)
    target = float(np.median(r["a_pc"][mask][:, :, 0]))
    pl = plant(out, r, mask, target, rng)
    res["plant"] = pl
    res["label"] = c["label"]
    res["reading"] = f"{c['label']}, {qualifier(c['label'], pl['label'])}"
    write_record(out / "reading.json", res, require=(("cells",),))  # a numeric key: "reading" is text
    print(json.dumps(res, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pass", "gate", "read"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    a = ap.parse_args(argv)
    return {"pass": run_pass, "gate": gate, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
