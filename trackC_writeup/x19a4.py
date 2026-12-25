"""X19a⁗: how far the turned heads' span reaches past PC 10 (`design-X19a4.md`, frozen before any output).

    METS_DATA=<main>/data python -m trackC_writeup.x19a4 measure   # CPU: a(PC 1..200) and a_r per turned head
    METS_DATA=<main>/data python -m trackC_writeup.x19a4 gate      # CPU: planted reaches 10, 30, 50
    METS_DATA=<main>/data python -m trackC_writeup.x19a4 read      # CPU: refuses without a passed gate

Tier 1, unregistered.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from core.records import write_record
from trackC_writeup import x19a3
from trackC_writeup import x19p_pc as xp

OUT = xp.DATA / "trackC" / "x19a4" / "2026-12-19"
STEP = x19a3.STEP
RUNS = x19a3.RUNS
K_ALL = 200
BLOCKS = ((0, 10), (10, 20), (20, 30), (30, 40), (40, 50))          # PCs 1–10 (reference), then the scored four
BESIDE = ((50, 100), (100, 200))
BAR = 0.5
N_BOOT = 5000
SEED = 20261219
KA_TOL = 1e-4
PLANTS = {10: "stops at 10", 30: "stops by 30", 50: "reaches 50"}
MAJORITY, MIN_SEEDS = 2 / 3, 5
STOP_LABELS = ("stops at 10", "stops by 20", "stops by 30", "stops by 40")


class Refused(RuntimeError):
    pass


# ---------------------------------------------------------------- the rule (pure)


def block_depth(d: np.ndarray, blocks: Sequence[Tuple[int, int]]) -> np.ndarray:
    """d (heads, prompts, K) depths; per block the median over heads and prompts of the block's mean depth."""
    return np.array([float(np.median(d[:, :, a:b].mean(-1))) for a, b in blocks])


def rho_ci(d: np.ndarray, blocks: Sequence[Tuple[int, int]], rng, n: int = N_BOOT) -> Dict:
    """ρ_b = δ_b / δ_ref (block 0 the reference), and CIs over heads resampled (prompts kept)."""
    means = np.stack([d[:, :, a:b].mean(-1) for a, b in blocks], -1)        # (heads, prompts, blocks)
    point = np.median(means.reshape(-1, len(blocks)), 0)
    idx = rng.integers(0, d.shape[0], size=(n, d.shape[0]))
    boot = np.array([np.median(means[i].reshape(-1, len(blocks)), 0) for i in idx])   # (n, blocks)
    rho_b = boot[:, 1:] / boot[:, :1]
    q = lambda x: [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]      # noqa: E731
    return {"delta": point.tolist(), "delta_ref_ci": q(boot[:, 0]), "rho": (point[1:] / point[0]).tolist(),
            "rho_ci": [q(rho_b[:, j]) for j in range(rho_b.shape[1])]}


def block_state(ci: Sequence[float], bar: float = BAR) -> str:
    if ci[0] > bar:
        return "reached"
    if ci[1] < bar:
        return "not reached"
    return "unclear"


def seed_label(ref_ci: Sequence[float], rho_cis: Sequence[Sequence[float]]) -> str:
    if ref_ci[0] <= 0 <= ref_ci[1]:
        return "not targeted"
    if ref_ci[1] < 0:
        # Added after #489's code review (not in the frozen rule): ρ is a ratio to δ_ref, so a negative δ_ref flips
        # every block's sign; such a seed is not read, like "not targeted". No seed of the 10 had it (δ_ref CI > 0.058).
        return "reference negative"
    for j, ci in enumerate(rho_cis):
        s = block_state(ci)
        if s == "not reached":
            return STOP_LABELS[j]
        if s == "unclear":
            return "unclear"
    return "reaches 50"


def reading(labels: Dict[str, str]) -> str:
    read = [x for x in labels.values() if x not in ("unclear", "not targeted", "reference negative")]
    if len(read) < MIN_SEEDS:
        return "too few"
    for lab in set(read):
        if read.count(lab) >= MAJORITY * len(read):
            return lab
    return "mixed"


# ---------------------------------------------------------------- measurement (CPU)


def directions_of(sv, p: int, li: int) -> np.ndarray:
    return sv[f"Vt_{p}_{li}"][:K_ALL].astype(np.float64).T              # (d, K_ALL)


def measure_seed(run: str) -> Dict[str, np.ndarray]:
    from trackC_writeup.c4_read import load_local
    from trackC_writeup.x19a import _snapshot, cosine_write, directions, eff_B, head_factors
    model = load_local(_snapshot(run, STEP), "cpu")
    mask = xp.turned(run, STEP)
    sv = np.load(x19a3.svd_path(run))
    P = sum(1 for k in sv.files if k.startswith("Vt_") and k.endswith("_0"))
    H = model.config.num_attention_heads
    Vr = None
    a_pc, a_r, where = [], [], []
    for li, layer in enumerate(model.gpt_neox.layers):
        if not mask[li].any():
            continue
        heads, g = head_factors(layer, H)
        U = [directions_of(sv, p, li) for p in range(P)]
        if Vr is None:
            Vr = directions(U[0].shape[0])
        for h in np.nonzero(mask[li])[0]:
            O, V = heads[h]
            Be = eff_B(V, g)
            ar = float(np.median(cosine_write(O, Be, Vr)))
            a_pc.append([cosine_write(O, Be, U[p]) for p in range(P)])
            a_r.append([ar] * P)
            where.append((li, int(h)))
    del model
    return {"a_pc": np.array(a_pc), "a_r": np.array(a_r), "heads": np.array(where)}


def known_answer(a_pc: np.ndarray, heads: np.ndarray) -> Dict:
    r0 = xp.load_rec(x19a3.XP_REC, "pythia-410m", STEP)
    ref = np.asarray(r0["a_pc"], float)[heads[:, 0], heads[:, 1]]          # (heads, P, 10)
    err = float(np.abs(a_pc[:, :, :10] - ref).max())
    return {"a_pc1_10_max_abs": err, "pass": bool(err <= KA_TOL)}


def measure(out: Path) -> None:
    (out / "records").mkdir(parents=True, exist_ok=True)
    for run in RUNS:
        f = out / "records" / f"{run}.npz"
        if f.exists() and str(np.load(f)["meas"]) == meas_sha():
            continue
        t0 = time.time()
        m = measure_seed(run)
        known = known_answer(m["a_pc"], m["heads"]) if run == "pythia-410m" else None
        if known is not None and not known["pass"]:
            raise Refused(f"seed 0 against X19a′'s a(PC 1–10): {known}")
        if not np.all(np.isfinite(m["a_pc"])) or m["a_pc"].size == 0:
            raise Refused(f"{run}: a empty or not finite")
        np.savez_compressed(f, meas=meas_sha(), code=code_sha(), known=json.dumps(known), **m)
        print(json.dumps({"run": run, "n": int(m["a_pc"].shape[0]), "known": known,
                          "a_pc1": float(np.median(m["a_pc"][:, :, 0])), "a_r": float(np.median(m["a_r"])),
                          "s": round(time.time() - t0, 1)}), flush=True)


def load(out: Path, run: str):
    r = np.load(out / "records" / f"{run}.npz")
    if str(r["meas"]) != meas_sha():
        raise Refused(f"{run}: record not from this measurement")
    return r


# ---------------------------------------------------------------- plants, gate, read


def plant_depths(run: str, heads: np.ndarray, target: float, ri: int) -> Dict[int, np.ndarray]:
    """Per planted rank r: depth d_k (heads, prompts, K_ALL) of −β P_r P_rᵀ + G, β matched on ``target``."""
    from trackC_writeup.x19a import directions
    sv = np.load(x19a3.svd_path(run))
    P = sum(1 for k in sv.files if k.startswith("Vt_") and k.endswith("_0"))
    parts = {r: ([], []) for r in PLANTS}
    Vr = None
    for li, h in heads:
        A, B = xp.gaussian_head(1024, x19a3.DH, np.random.default_rng([SEED, ri, 1, int(li), int(h)]))
        rows = {r: ([], []) for r in PLANTS}
        for p in range(P):
            U = directions_of(sv, p, li)
            if Vr is None:
                Vr = directions(U.shape[0])
            yU, yR = A @ (B @ U), A @ (B @ Vr)
            for r in PLANTS:
                Pr = U[:, :r]
                xU = Pr @ (Pr.T @ U)
                xR = Pr @ (Pr.T @ Vr)
                rows[r][0].append(xp.cos_parts(U, xU, yU))
                rows[r][1].append(xp.cos_parts(Vr, xR, yR))
        for r in PLANTS:
            parts[r][0].append(rows[r][0])
            parts[r][1].append(rows[r][1])
    out = {}
    for r in PLANTS:
        pu, pr = np.array(parts[r][0]), np.array(parts[r][1])               # (heads, P, K or 200, 5)
        f = lambda b: float(np.median(xp.a_of_beta(pu[:, :, 0], b)))          # noqa: E731
        beta = xp.match_beta(target, f)
        a_u = xp.a_of_beta(pu, beta)
        a_r = np.median(xp.a_of_beta(pr, beta), -1)
        out[r] = a_r[:, :, None] - a_u
    return out


def inputs_of(out: Path) -> Dict[str, str]:
    return {run: hashlib.sha256((out / "records" / f"{run}.npz").read_bytes()).hexdigest()[:12] for run in RUNS}


def gate(out: Path) -> int:
    rng = np.random.default_rng(SEED + 1)
    res = {"code": code_sha(), "meas": meas_sha(), "inputs": inputs_of(out), "seeds": {}}
    for ri, run in enumerate(RUNS):
        r = load(out, run)
        target = float(np.median(r["a_pc"][:, :, 0]))
        got = {}
        for rank, d in plant_depths(run, r["heads"], target, ri).items():
            rc = rho_ci(d, BLOCKS, rng)
            lab = seed_label(rc["delta_ref_ci"], rc["rho_ci"])
            got[str(rank)] = {"label": lab, "ok": lab == PLANTS[rank], "rho": rc["rho"]}
        res["seeds"][run] = {**got, "pass": all(g["ok"] for g in got.values())}
        print(json.dumps({run: {k: (v["label"], [round(x, 2) for x in v["rho"]]) for k, v in got.items()}}), flush=True)
    res["pass"] = all(s["pass"] for s in res["seeds"].values())
    write_record(out / "gate.json", res, require=(("seeds",),))
    return 0 if res["pass"] else 2


def read(out: Path) -> int:
    g = json.loads((out / "gate.json").read_text())
    if not g.get("pass") or g.get("meas") != meas_sha() or g.get("inputs") != inputs_of(out):
        raise Refused("no passed gate on these records and this measurement")
    rng = np.random.default_rng(SEED + 2)
    res = {"code": code_sha(), "meas": meas_sha(), "inputs": inputs_of(out), "seeds": {}}
    labels = {}
    for run in RUNS:
        r = load(out, run)
        d = r["a_r"][:, :, None] - r["a_pc"]
        rc = rho_ci(d, BLOCKS, rng)
        lab = seed_label(rc["delta_ref_ci"], rc["rho_ci"])
        bes = rho_ci(d, ((0, 10),) + BESIDE, rng)
        labels[run] = lab
        res["seeds"][run] = {"label": lab, **rc, "beside_rho": bes["rho"], "beside_rho_ci": bes["rho_ci"],
                             "depth_by_k": np.median(d.reshape(-1, d.shape[-1]), 0).tolist(), "n": int(d.shape[0])}
        print(json.dumps({run: (lab, [round(x, 3) for x in rc["rho"]], [round(x, 3) for x in bes["rho"]])}), flush=True)
    res["labels"] = labels
    res["reading"] = reading(labels)
    write_record(out / "reading.json", res, require=(("seeds",),))
    print(json.dumps({"reading": res["reading"]}))
    return 0


# ---------------------------------------------------------------- code identity


def meas_sha() -> str:
    from trackC_writeup import x19a
    h = hashlib.sha256()
    for f in (directions_of, measure_seed, x19a.cosine_write, x19a.eff_B, x19a.head_factors, x19a.directions):
        h.update(inspect.getsource(f).encode())
    h.update(repr({"K_ALL": K_ALL, "STEP": STEP, "RUNS": RUNS}).encode())
    return h.hexdigest()[:12]


def code_sha() -> str:
    return hashlib.sha256((xp.REPO / "trackC_writeup/x19a4.py").read_bytes()).hexdigest()[:12]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("measure", "gate", "read"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "measure":
        measure(out)
        return 0
    return gate(out) if a.cmd == "gate" else read(out)


if __name__ == "__main__":
    sys.exit(main())
