"""X19a‴: the flat profile, read (`design-X19a3.md`, frozen before any output).

    METS_DATA=<main>/data HF_HOME=… python -m trackC_writeup.x19a3 pass     # GPU, resumable; seed 0 is the known answer
    METS_DATA=<main>/data python -m trackC_writeup.x19a3 gate               # CPU: plants in the real cell's place
    METS_DATA=<main>/data python -m trackC_writeup.x19a3 read               # CPU: refuses without a passed gate

Per turned head and prompt, b = the least-squares slope of a(PC_k) on ln var_k (k = 1..10); B = the cell's median.
λ = (B_real − B_span) / (B_var − B_span) between a uniform span plant (−β P Pᵀ + G) and the variance plant
(−β Ĉ + G), each matched on the cell's median a(PC 1). The measurement is X19a′'s (`x19p_pc`), unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from core.records import write_record
from trackC_writeup import x19p_pc as xp

REPO = xp.REPO
DATA = xp.DATA
HDD = DATA / "trackC" / "x19a3" / "2026-12-18" / "records"     # ≈ 0.3 GB a cell; WDS_500 (SSUNG_1TB is at 79 %)
OUT = DATA / "trackC" / "x19a3" / "2026-12-18"
XP_REC = DATA / "trackC" / "x19p" / "2026-12-17-pc3"     # X19a′'s records of record (status-C "Re-runs after CodeRabbit on #486")
STEP = 1000
RUNS = ("pythia-410m",) + tuple(f"pythia-410m-seed{i}" for i in range(1, 10))
K = xp.K
SEED = 20261218
N_BOOT = xp.N_BOOT
LAMBDA_BAR = 0.5
MAJORITY = 2 / 3
MIN_SEEDS = 5
DH = 64
NOT_TARGETED, REFUSED, SPAN, VARIANCE, UNCLEAR = (
    "not targeted", "refused", "uniform span", "variance-weighted", "unclear")


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/x19a3.py").read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- statistics (pure numpy; tested)


def slopes(a_pc: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Least-squares slope of a(PC_k) on ln var_k over k = 1..K; a_pc and var (..., K), same leading shape."""
    x = np.log(np.asarray(var, float)[..., :K])
    y = np.asarray(a_pc, float)[..., :K]
    xc = x - x.mean(-1, keepdims=True)
    return (xc * (y - y.mean(-1, keepdims=True))).sum(-1) / np.maximum((xc * xc).sum(-1), 1e-300)


def _boot_medians(X: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.array([np.median(X[i]) for i in idx])


def shape_rule(p1_real: np.ndarray, b_real: np.ndarray, b_span: np.ndarray, b_var: np.ndarray, rng) -> Dict:
    """All arrays (heads, prompts). The design's table, first match wins; one bootstrap over heads shared by all."""
    p_hi = xp.boot_median_ci_rows(p1_real, rng)[1]
    out = {"p1_median": float(np.median(p1_real)), "p1_ci_hi": p_hi}
    if p_hi > xp.P_BAR:
        return {**out, "label": NOT_TARGETED}
    idx = rng.integers(0, b_real.shape[0], size=(N_BOOT, b_real.shape[0]))
    Br, Bs, Bv = (float(np.median(b)) for b in (b_real, b_span, b_var))
    dr, ds, dv = (_boot_medians(b, idx) for b in (b_real, b_span, b_var))
    ci = lambda d: [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]   # noqa: E731
    cs, cv = ci(ds), ci(dv)
    out.update({"B_real": Br, "B_span": Bs, "B_var": Bv, "ci_B_real": ci(dr), "ci_B_span": cs, "ci_B_var": cv})
    if not (cs[1] < cv[0] or cv[1] < cs[0]):
        return {**out, "label": REFUSED}
    lam = (dr - ds) / (dv - ds)
    lci = ci(lam)
    out.update({"lambda": (Br - Bs) / (Bv - Bs), "ci_lambda": lci})
    if lci[1] < LAMBDA_BAR:
        return {**out, "label": SPAN}
    if lci[0] > LAMBDA_BAR:
        return {**out, "label": VARIANCE}
    return {**out, "label": UNCLEAR}


def reading(labels: Dict[str, str]) -> str:
    """Across seeds: among seeds read (neither not targeted nor refused), ≥ 2/3 one family wins; < 5 read: too few."""
    read = [x for x in labels.values() if x not in (NOT_TARGETED, REFUSED)]
    if len(read) < MIN_SEEDS:
        return "too few"
    for lab in (SPAN, VARIANCE):
        if sum(x == lab for x in read) >= MAJORITY * len(read):
            return lab
    return "mixed"


# ---------------------------------------------------------------- the pass (GPU)


def rec_path(run: str) -> Path:
    return HDD / run / f"step{STEP}.npz"


def svd_path(run: str) -> Path:
    return HDD / run / f"step{STEP}_svd.npz"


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
    HDD.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    for run in a.runs:
        f = rec_path(run)
        if f.exists():
            if str(np.load(f)["meas"]) != xp.meas_sha():
                raise Refused(f"{f} was written by another measurement")
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        model = load_local(_snapshot(run, STEP), device)
        pcs, var, toks, svds = [], [], [], []
        for pi, p in enumerate(V1):
            pc, vs, tk, svd, _ = xp.one_prompt(model, tok, p, pi, device, True)
            pcs.append(pc); var.append(vs); toks.append(tk); svds.append(svd)
        pcs, var, toks = np.array(pcs), np.array(var), np.array(toks)
        model = model.to("cpu")
        torch.cuda.empty_cache()
        hd = xp.head_a(model, pcs, toks, directions(pcs.shape[-1]))
        known = None
        if run == "pythia-410m":                    # the known answer: X19a′'s stored record of this cell
            r0 = xp.load_rec(XP_REC, run, STEP)
            ea = float(np.abs(hd["a_pc"] - r0["a_pc"]).max())
            ep = float(np.abs(hd["p_pc"] - r0["p_pc"]).max())
            if ea > xp.A_TOL or ep > xp.A_TOL:
                raise Refused(f"seed 0 against X19a′: a {ea:.2e}, p {ep:.2e}")
            known = {"a_max_abs": ea, "p_max_abs": ep}
        for k, x in hd.items():
            if x.size == 0 or not np.all(np.isfinite(x)):
                raise Refused(f"{run}: {k} empty or not finite")
        np.savez(svd_path(run), **{f"S_{p}_{l}": svds[p][l][0] for p in range(len(V1)) for l in range(len(svds[p]))},
                 **{f"Vt_{p}_{l}": svds[p][l][1] for p in range(len(V1)) for l in range(len(svds[p]))})
        np.savez_compressed(f, code=code_sha(), meas=xp.meas_sha(), pcs=pcs, var=var, known=json.dumps(known),
                            a_pc=hd["a_pc"], p_pc=hd["p_pc"])
        del model
        print(json.dumps({"run": run, "known": known, "a_pc1_median": float(np.median(hd["a_pc"][..., 0])),
                          "s": round(time.time() - t0, 1)}), flush=True)
    return 0


# ---------------------------------------------------------------- plants, gate and read (CPU)


def load(run: str):
    r = np.load(rec_path(run))
    if str(r["meas"]) != xp.meas_sha():
        raise Refused(f"{run}: record not from X19a′'s measurement ({xp.meas_sha()})")
    return r


def plant_parts(run: str, r, mask: np.ndarray, draw: int) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """cos_parts for the span and variance plants at PCs and at the random directions, and G alone's a,
    per turned head and prompt; G drawn per (seed run, draw, layer, head)."""
    from trackC_writeup.x19a import directions
    pcs = r["pcs"]
    d = pcs.shape[-1]
    Vr = directions(d)
    sv = np.load(svd_path(run))
    ri = RUNS.index(run)
    cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

    def cx(p, li, U):
        S, Vt = sv[f"S_{p}_{li}"].astype(float), sv[f"Vt_{p}_{li}"].astype(float)
        w = S ** 2
        return Vt.T @ (w[:, None] * (Vt @ U)) / np.sqrt((w ** 2).sum())
    sp_pc, sp_r, va_pc, va_r, g_pc, g_r = [], [], [], [], [], []
    for li, h in zip(*np.nonzero(mask)):
        A, B = xp.gaussian_head(d, DH, np.random.default_rng([SEED, ri, draw, int(li), int(h)]))
        rows = [[], [], [], [], [], []]
        for p in range(pcs.shape[0]):
            P = pcs[p, li].T                                         # (d, K)
            if (p, li) not in cache:
                cache[(p, li)] = (cx(p, li, P), cx(p, li, Vr))
            cP, cR = cache[(p, li)]
            yP, yR = A @ (B @ P), A @ (B @ Vr)
            rows[0].append(xp.cos_parts(P, P, yP))                  # P Pᵀ P = P
            rows[1].append(xp.cos_parts(Vr, P @ (P.T @ Vr), yR))
            rows[2].append(xp.cos_parts(P, cP, yP))
            rows[3].append(xp.cos_parts(Vr, cR, yR))
            rows[4].append((P * yP).sum(0) / np.linalg.norm(yP, axis=0))
            rows[5].append((Vr * yR).sum(0) / np.linalg.norm(yR, axis=0))
        for acc, row in zip((sp_pc, sp_r, va_pc, va_r, g_pc, g_r), rows):
            acc.append(row)
    return {"span": (np.array(sp_pc), np.array(sp_r)), "var": (np.array(va_pc), np.array(va_r)),
            "none": (np.array(g_pc), np.array(g_r))}


def plant_a(parts_pc: np.ndarray, parts_r: np.ndarray, target: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """a at the PCs and p (against the random directions) of a plant matched on the median a(PC 1)."""
    f = lambda b: float(np.median(xp.a_of_beta(parts_pc[:, :, 0], b)))   # noqa: E731
    beta = xp.match_beta(target, f)
    a_pc = xp.a_of_beta(parts_pc, beta)
    a_r = xp.a_of_beta(parts_r, beta)
    return a_pc, (a_r[:, :, None, :] <= a_pc[:, :, :, None]).mean(-1), beta


def real_of(r, mask: np.ndarray):
    L, H = mask.shape
    sel = mask.ravel()
    a = r["a_pc"].reshape(L * H, -1, K)[sel]
    p = r["p_pc"].reshape(L * H, -1, K)[sel]
    var = var_of(r, mask)
    return a, p, var


def var_of(r, mask: np.ndarray) -> np.ndarray:
    """Each turned head's layer's PC variance shares, (heads, prompts, K)."""
    li = np.nonzero(mask)[0]
    return np.transpose(r["var"], (1, 0, 2))[li]


def read_seed(run: str, a_real, p_real, var, refs, rng) -> Dict:
    """The rule on one cell: ``refs`` from `plant_parts` (draw 0), matched on the real median a(PC 1)."""
    p1_hi = xp.boot_median_ci_rows(p_real[:, :, 0], rng)[1]
    if p1_hi > xp.P_BAR:
        return {"label": NOT_TARGETED, "p1_ci_hi": p1_hi, "n": int(a_real.shape[0])}
    target = float(np.median(a_real[:, :, 0]))
    a_s, _, bs = plant_a(*refs["span"], target)
    a_v, _, bv = plant_a(*refs["var"], target)
    out = shape_rule(p_real[:, :, 0], slopes(a_real, var), slopes(a_s, var), slopes(a_v, var), rng)
    out.update({"n": int(a_real.shape[0]), "beta_span": bs, "beta_var": bv, "target_a_pc1": target,
                "a_median_by_k": {"real": np.median(a_real, (0, 1)).tolist(), "span": np.median(a_s, (0, 1)).tolist(),
                                  "var": np.median(a_v, (0, 1)).tolist()}})
    return out


def inputs_of() -> Dict[str, str]:
    return {run: hashlib.sha256(rec_path(run).read_bytes()).hexdigest()[:12] for run in RUNS if rec_path(run).exists()}


def gate(a) -> int:
    """Plants (draw 1) in the real cell's place, each seed's own directions and turned heads: span → uniform span,
    variance → variance-weighted, G alone → not targeted."""
    rng = np.random.default_rng(SEED + 1)
    res = {"code": code_sha(), "meas": xp.meas_sha(), "inputs": inputs_of(), "seeds": {}}
    want = {"span": SPAN, "var": VARIANCE, "none": NOT_TARGETED}
    for run in RUNS:
        r = load(run)
        mask = xp.turned(run, STEP)
        a_real = real_of(r, mask)[0]
        var = var_of(r, mask)
        refs = plant_parts(run, r, mask, 0)
        fake = plant_parts(run, r, mask, 1)
        target = float(np.median(a_real[:, :, 0]))
        got = {}
        for kind, lab in want.items():
            if kind == "none":
                a_pc, a_r = fake["none"]
                p_pc = (a_r[:, :, None, :] <= a_pc[:, :, :, None]).mean(-1)
            else:
                a_pc, p_pc, _ = plant_a(*fake[kind], target)
            rr = read_seed(run, a_pc, p_pc, var, refs, rng)
            got[kind] = {"label": rr["label"], "ok": rr["label"] == lab,   # no λ when not targeted: omitted, not None
                         **{k: rr[k] for k in ("lambda", "ci_lambda") if k in rr}}
        res["seeds"][run] = {**got, "pass": all(g["ok"] for g in got.values())}
        print(json.dumps({run: {k: (v["label"], v.get("lambda")) for k, v in got.items()}}), flush=True)
    res["n_pass"] = sum(s["pass"] for s in res["seeds"].values())
    res["pass"] = res["n_pass"] >= MIN_SEEDS
    write_record(OUT / "gate.json", res, require=(("seeds",),))
    return 0 if res["pass"] else 2


def read(a) -> int:
    gp = OUT / "gate.json"
    g = json.loads(gp.read_text()) if gp.exists() else None
    if not g or not g.get("pass") or g.get("code") != code_sha() or g.get("meas") != xp.meas_sha():
        raise Refused("no passed gate from this code and measurement: run `gate` first")
    if g.get("inputs") != inputs_of():
        raise Refused("the gate was calibrated on other inputs: run `gate` again")
    rng = np.random.default_rng(SEED + 2)
    res = {"code": code_sha(), "meas": xp.meas_sha(), "gate": "pass", "seeds": {}}
    labels = {}
    for run in RUNS:
        if not g["seeds"][run]["pass"]:
            res["seeds"][run] = {"label": "gate failed"}
            continue
        r = load(run)
        mask = xp.turned(run, STEP)
        a_real, p_real, var = real_of(r, mask)
        res["seeds"][run] = read_seed(run, a_real, p_real, var, plant_parts(run, r, mask, 0), rng)
        labels[run] = res["seeds"][run]["label"]
        print(json.dumps({run: {k: res["seeds"][run].get(k) for k in ("label", "lambda", "ci_lambda", "B_real")}}),
              flush=True)
    res["labels"] = labels
    res["reading"] = reading(labels)
    lams = [s["lambda"] for s in res["seeds"].values() if "lambda" in s]
    br = [s["B_real"] for s in res["seeds"].values() if "B_real" in s]
    r512 = xp.load_rec(XP_REC, "pythia-410m", 512)
    m512 = xp.turned("pythia-410m", 512)
    a5, _, v5 = real_of(r512, m512)
    res["beside"] = {"lambda_median": float(np.median(lams)) if lams else None,
                     "B_real_range": [float(min(br)), float(max(br))] if br else None,
                     "seed0_step512_B_real": float(np.median(slopes(a5, v5)))}
    write_record(OUT / "reading.json", res, require=(("seeds",),))
    print(json.dumps({"reading": res["reading"], **res["beside"]}, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pass", "gate", "read"))
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    a = ap.parse_args(argv)
    return {"pass": run_pass, "gate": gate, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
