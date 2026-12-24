"""X16: E1–E4 of `MATH_TRAINING_SYMMETRY.md` §5 on released checkpoints (design §13; tier 1, description).

Weights only, CPU, no forward pass. Per head: E1 the drift of the quantity exact gradient flow with decay keeps
(Ψ = V Vᵀ − Oᵀ O for OV, Q Qᵀ − K Kᵀ on the non-rotary rows for QK, each rotary pair's trace), E2 which rotary pairs and
non-rotary directions have decayed away, E3 the symmetric fraction and real-eigenvalue share against their values at the
init, E4 stable ranks.

    python -m tools.ts_invariants toy                      # the planted checks; refuses
    python -m tools.ts_invariants run pythia-410m pythia-70m   # data/ts/x16/<model>.json (main tree)
    python -m tools.ts_invariants read                     # data/ts/x16/reading.json

Does not show why anything moves: E1 says how far from exact flow the weights are, not which part of the optimiser or
data did it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("METS_DATA", str(REPO / "data"))) / "ts" / "x16"
LAM, W, T = 0.1, 1430, 143000
PEAK = {"pythia-70m": 1e-3, "pythia-410m": 3e-4}
SHAPE = {512: (6, 8), 1024: (24, 16)}        # d → (layers, heads)
ROT = 16                                     # rotary dims of a 64-dim head
PAIRS = 8
OFF_FACTOR = 2.0                             # placed (§13 E2): off at ≤ 2 × what decay alone leaves
MARKS_DRIFT = (0.1, 0.5)                     # placed (§13 E1)
MARKS_Z = (3.0, 33.0)                        # placed (§13 E3)
N_NULL_CORES = 2000                          # placed (§13 E3 (ii))
MEMBERS = ((5, 2), (7, 8), (12, 5), (8, 6), (11, 14), (10, 7))     # 410m's named induction set
N_SETS = 10000                               # placed (§13 E4)
SYM_TOL = 1e-9                               # placed (§13 planted checks)


class TsError(RuntimeError):
    pass


def tau1(step: int, peak: float) -> float:
    """Σ η over steps 0..step−1 under NeoX's schedule (`tools/ts_weights.lr`'s form)."""
    i = np.arange(step, dtype=np.float64)
    r = np.where(i <= W, peak * i / W, np.maximum(0.1 * peak, peak / 2 * (np.cos(math.pi * (i - W) / T) + 1)))
    return float(r.sum())


# ---------------------------------------------------------------- per head (pure)

def psi(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A Aᵀ − B Bᵀ for factors with their hidden dimension on the rows (k × n)."""
    return A @ A.T - B @ B.T


def scale(A: np.ndarray, B: np.ndarray) -> float:
    return float((np.linalg.norm(A @ A.T) + np.linalg.norm(B @ B.T)) / 2)


def drift(P_t: np.ndarray, P_0: np.ndarray, keep: float, N_t: float) -> float:
    """‖Ψ_t − keep·Ψ_0‖ / N_t."""
    return float(np.linalg.norm(P_t - keep * P_0) / N_t) if N_t > 0 else float("nan")


def sym_fraction(A: np.ndarray, B: np.ndarray) -> float:
    """‖sym M‖²/‖M‖² for M = A B (A n × k, B k × n), through k × k products only."""
    fro2 = float(np.sum((A.T @ A) * (B @ B.T).T))
    BA = B @ A
    return float((fro2 + np.trace(BA @ BA)) / 2 / fro2) if fro2 > 0 else float("nan")


def sym_fraction_direct(A: np.ndarray, B: np.ndarray) -> float:
    M = A @ B
    S = (M + M.T) / 2
    return float(np.sum(S * S) / np.sum(M * M))


def real_share(A: np.ndarray, B: np.ndarray) -> float:
    """The share of real eigenvalues of the k × k core B A (numpy returns exact zero imaginary parts for them)."""
    lam = np.linalg.eigvals(B @ A)
    return float(np.mean(lam.imag == 0))


def singular_values(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Of M = A B (A n × k, B k × n), through the two k × k triangular factors."""
    R1 = np.linalg.qr(A, mode="r")
    R2 = np.linalg.qr(B.T, mode="r")
    return np.linalg.svd(R1 @ R2.T, compute_uv=False)


def stable_rank(s: np.ndarray) -> float:
    return float(np.sum(s ** 2) / s[0] ** 2) if s.size and s[0] > 0 else 0.0


def stable_rank_rows(D: np.ndarray) -> float:
    """sr of a k × n matrix through its k × k Gram."""
    w = np.linalg.eigvalsh(D @ D.T)
    return float(max(w.sum(), 0.0) / w[-1]) if w[-1] > 0 else 0.0


def pair_rows(i: int) -> List[int]:
    """NeoX's RoPE rotates head dim i with dim i + 8 (`rotate_half` on the 16 rotary dims)."""
    return [i, i + PAIRS]


def pair_norm(Q: np.ndarray, K: np.ndarray, i: int) -> float:
    return float(np.linalg.norm(Q[pair_rows(i)]) * np.linalg.norm(K[pair_rows(i)]))


def is_off(now: float, init: float, keep: float) -> bool:
    """``keep`` = e^{−2λτ₁}: what a product of two undriven factors keeps."""
    return bool(now <= OFF_FACTOR * keep * init)


def real_share_null(k: int, d: int, n: int = N_NULL_CORES, seed: int = 0) -> Dict[str, float]:
    """Real-eigenvalue share of Gaussian cores B A (B k × d, A d × k)."""
    rng = np.random.default_rng(seed)
    x = np.array([real_share(rng.standard_normal((d, k)), rng.standard_normal((k, d))) for _ in range(n)])
    return {"mean": float(x.mean()), "q025": float(np.quantile(x, 0.025)), "q975": float(np.quantile(x, 0.975)),
            "se": float(x.std() / math.sqrt(n))}


def head_factors(qkv: np.ndarray, bias: np.ndarray, dense: np.ndarray, gamma: np.ndarray, nh: int, h: int) -> Dict:
    """Head h's factors from the layer's `query_key_value` (3·nh·64 × d), its bias, `attention.dense` (d × d) and the
    input LayerNorm's gain. V carries the gain; O is d × 64."""
    dh = dense.shape[0] // nh
    q3, b3 = qkv.reshape(nh, 3 * dh, -1), bias.reshape(nh, 3, dh)
    return {"Q": q3[h, :dh], "K": q3[h, dh:2 * dh], "V": q3[h, 2 * dh:], "O": dense[:, h * dh:(h + 1) * dh],
            "Vg": q3[h, 2 * dh:] * gamma, "bQ": b3[h, 0], "bK": b3[h, 1], "bV": b3[h, 2]}


def head_record(f: Dict, f0: Dict, keep: float, check: bool = False) -> Dict:
    """E1–E4's per-head numbers at one checkpoint, against the same head at step 0 (``f0``); ``keep`` = e^{−2λτ₁}."""
    out: Dict = {}
    V, Ot, V0, Ot0 = f["V"], f["O"].T, f0["V"], f0["O"].T
    N = scale(V, Ot)
    out["e1_ov"] = drift(psi(V, Ot), psi(V0, Ot0), keep, N)
    bv = np.outer(f["bV"], f["bV"])
    out["e1_ov_aug"] = drift(psi(V, Ot) + bv, psi(V0, Ot0) + np.outer(f0["bV"], f0["bV"]), keep, N)
    out["bias_ov"] = float(np.linalg.norm(bv) / N)
    Q, K, Q0, K0 = f["Q"][ROT:], f["K"][ROT:], f0["Q"][ROT:], f0["K"][ROT:]
    Nq = scale(Q, K)
    out["e1_qk"] = drift(psi(Q, K), psi(Q0, K0), keep, Nq)
    b = lambda g: np.outer(g["bQ"][ROT:], g["bQ"][ROT:]) - np.outer(g["bK"][ROT:], g["bK"][ROT:])   # noqa: E731
    out["e1_qk_aug"] = drift(psi(Q, K) + b(f), psi(Q0, K0) + b(f0), keep, Nq)
    out["bias_qk"] = float(np.linalg.norm(b(f)) / Nq)
    tr, off, ratio = [], [], []
    for i in range(PAIRS):
        r = pair_rows(i)
        n_t = scale(f["Q"][r], f["K"][r])
        tr.append(float(abs(np.trace(psi(f["Q"][r], f["K"][r])) - keep * np.trace(psi(f0["Q"][r], f0["K"][r]))) / n_t))
        now, init = pair_norm(f["Q"], f["K"], i), pair_norm(f0["Q"], f0["K"], i)
        off.append(is_off(now, init, keep))
        ratio.append(now / (keep * init) if keep * init > 0 else float("inf"))
    out["e1_pair_trace"] = float(np.median(tr))
    out["pairs_off"], out["pair_ratio_min"] = int(sum(off)), float(min(ratio))
    s, s0 = singular_values(Q.T, K), singular_values(Q0.T, K0)
    out["dirs_off"] = int(np.sum(s <= OFF_FACTOR * keep * s0))            # rank by rank, both descending
    A_qk, B_qk, A_ov, B_ov = Q.T, K, f["O"], f["Vg"]
    out["sym_qk"], out["sym_ov"] = sym_fraction(A_qk, B_qk), sym_fraction(A_ov, B_ov)
    if check:
        for A, Bm, v in ((A_qk, B_qk, out["sym_qk"]), (A_ov, B_ov, out["sym_ov"])):
            d = sym_fraction_direct(A, Bm)
            if not abs(d - v) <= SYM_TOL:
                raise TsError(f"symmetric fraction: small-core {v} against direct {d}")
    out["real_qk"], out["real_ov"] = real_share(A_qk, B_qk), real_share(A_ov, B_ov)
    out["sr_qk"], out["sr_ov"] = stable_rank(s), stable_rank(singular_values(A_ov, B_ov))
    for name, x, x0 in (("Q", f["Q"], f0["Q"]), ("K", f["K"], f0["K"]), ("V", f["V"], f0["V"]),
                        ("O", f["O"].T, f0["O"].T)):
        out[f"sr_d{name}"] = stable_rank_rows(x - x0)
    return out


# ---------------------------------------------------------------- the planted checks

def toy(steps: int = 3000, seed: int = 0) -> Dict:
    """A factored map M = O V (d = 64, k = 8) fitted to a random target: gradient descent with decay must keep Ψ
    (δ ≤ 0.01) and AdamW on the same problem must not (δ ≥ 0.1)."""
    rng = np.random.default_rng(seed)
    d, k, lam = 64, 8, LAM
    Tm = rng.standard_normal((d, k)) @ rng.standard_normal((k, d)) / d
    O0 = rng.standard_normal((d, k)) * 0.01
    V0 = rng.standard_normal((k, d)) * math.sqrt(2 / (5 * d))
    res = {}
    for name, eta in (("gd", 1e-2), ("adamw", 1e-2)):
        O, V = O0.copy(), V0.copy()
        m, v = [np.zeros_like(O), np.zeros_like(V)], [np.zeros_like(O), np.zeros_like(V)]
        for t in range(1, steps + 1):
            E = O @ V - Tm
            g = [E @ V.T, O.T @ E]
            if name == "gd":
                O, V = O * (1 - eta * lam) - eta * g[0], V * (1 - eta * lam) - eta * g[1]
            else:
                new = []
                for j, (p, gj) in enumerate(zip((O, V), g)):
                    m[j] = 0.9 * m[j] + 0.1 * gj
                    v[j] = 0.95 * v[j] + 0.05 * gj ** 2
                    step = (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.95 ** t)) + 1e-8)
                    new.append(p * (1 - eta * lam) - eta * step)
                O, V = new
        keep = math.exp(-2 * lam * eta * steps)
        res[name] = {"drift": drift(psi(V, O.T), psi(V0, O0.T), keep, scale(V, O.T)),
                     "loss": float(0.5 * np.sum((O @ V - Tm) ** 2))}
    res["pass"] = bool(res["gd"]["drift"] <= 0.01 and res["adamw"]["drift"] >= 0.1)
    # a planted pair decayed by decay alone reads off; a driven one does not
    q = rng.standard_normal((16, d))
    keep = math.exp(-2 * lam * 5.0)
    res["pair_off"] = bool(is_off(pair_norm(q * math.sqrt(keep), q * math.sqrt(keep), 3), pair_norm(q, q, 3), keep))
    res["pair_on"] = bool(not is_off(pair_norm(q, q, 3), pair_norm(q, q, 3), keep))
    res["pass"] = res["pass"] and res["pair_off"] and res["pair_on"]
    return res


# ---------------------------------------------------------------- the run (checkpoints)

def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def steps_of(model: str, hub: str) -> List[int]:
    refs = os.listdir(f"{hub}/models--EleutherAI--{model}/refs")
    return sorted(int(r[4:]) for r in refs if r.startswith("step"))


def check_complete(rec: Dict, steps: Sequence[int], name: str) -> None:
    """A record is saved after each step, so an interrupted run's record looks like a whole one: refuse it."""
    missing = [t for t in steps if str(t) not in rec["steps"]]
    if missing:
        raise TsError(f"{name}: {len(missing)} checkpoint(s) without a record (first {missing[0]}); `run` resumes")


def run(model: str, out: Path) -> Dict:
    from core.records import write_record
    from tools.ts_weights import HUB, Ckpt
    peak = PEAK[model]
    steps = steps_of(model, HUB)
    p0 = Ckpt(model, 0)
    d = p0["gpt_neox.embed_in.weight"].shape[1]
    L, nh = SHAPE[d]
    key = lambda l, n: f"gpt_neox.layers.{l}.{n}"                                              # noqa: E731

    def layer(p, l):
        return (p[key(l, "attention.query_key_value.weight")], p[key(l, "attention.query_key_value.bias")],
                p[key(l, "attention.dense.weight")], p[key(l, "input_layernorm.weight")])

    init = [layer(p0, l) for l in range(L)]
    path = out / f"{model}.json"
    rec = json.loads(path.read_text()) if path.exists() else {
        "model": model, "code": code_sha(), "peak": peak, "d": d, "layers": L, "heads": nh, "rev0": p0.rev, "steps": {}}
    if rec["code"] != code_sha():
        raise TsError(f"{path} was written by code {rec['code']}; not resuming")
    for t in steps:
        if str(t) in rec["steps"]:
            continue
        p = Ckpt(model, t)
        tau = tau1(t, peak)
        keep = math.exp(-2 * LAM * tau)
        heads = []
        for l in range(L):
            now = layer(p, l)
            for h in range(nh):
                f, f0 = head_factors(*now, nh, h), head_factors(*init[l], nh, h)
                heads.append(head_record(f, f0, keep, check=(l == 0 and h == 0)))
        cols = {k: [x[k] for x in heads] for k in heads[0]}
        rec["steps"][str(t)] = {"rev": p.rev, "tau1": tau, "keep": keep, "heads": cols}
        write_record(path, rec, require=["steps"])
        print(f"{model} {t:>6}: δ_ov {np.median(cols['e1_ov']):.3f} δ_qk {np.median(cols['e1_qk']):.3f} pairs off "
              f"{sum(cols['pairs_off'])}/{PAIRS * len(heads)} sym ov {np.median(cols['sym_ov']):.5f} qk "
              f"{np.median(cols['sym_qk']):.5f} sr ov {np.median(cols['sr_ov']):.1f}", flush=True)
    return rec


# ---------------------------------------------------------------- the reading (pure over the records)

def first_over(series: Sequence, mark: float) -> Optional[int]:
    """The first step whose value exceeds ``mark`` (series: (step, value) in step order)."""
    for t, v in series:
        if v > mark:
            return int(t)
    return None


def members_contrast(sr_256: Sequence[float], sr_1000: Sequence[float], L: int, nh: int, members=MEMBERS,
                     n_sets: int = N_SETS, seed: int = 0) -> Dict:
    """E4: median over members of sr(1000) − sr(256) against layer-matched random sets of the other heads."""
    diff = np.asarray(sr_1000, float) - np.asarray(sr_256, float)
    idx = lambda l, h: l * nh + h                                                              # noqa: E731
    taken = {idx(l, h) for l, h in members}
    pools = [np.array([idx(l, h) for h in range(nh) if idx(l, h) not in taken]) for l, _ in members]
    obs = float(np.median(diff[[idx(l, h) for l, h in members]]))
    rng = np.random.default_rng(seed)
    rand = np.empty(n_sets)
    for j in range(n_sets):
        pick: List[int] = []
        for pool in pools:
            free = pool[~np.isin(pool, pick)]
            pick.append(int(rng.choice(free)))
        rand[j] = np.median(diff[pick])
    hi = (1 + int(np.sum(rand >= obs))) / (n_sets + 1)
    lo = (1 + int(np.sum(rand <= obs))) / (n_sets + 1)
    return {"members": obs, "random_median": float(np.median(rand)),
            "random_q025": float(np.quantile(rand, 0.025)), "random_q975": float(np.quantile(rand, 0.975)),
            "p_two_sided": float(min(1.0, 2 * min(hi, lo)))}


def read_model(rec: Dict, nulls: Dict) -> Dict:
    steps = sorted(int(t) for t in rec["steps"])
    d, L, nh = rec["d"], rec["layers"], rec["heads"]
    col = lambda t, k: np.asarray(rec["steps"][str(t)]["heads"][k], float)                     # noqa: E731
    mean0, sd0 = 0.5 + 1 / (2 * d), 1 / (math.sqrt(2) * d)
    out: Dict = {"steps": steps, "e1": {}, "e2": {}, "e3": {}, "e4": {}}
    for k in ("e1_ov", "e1_ov_aug", "e1_qk", "e1_qk_aug", "e1_pair_trace", "bias_ov", "bias_qk"):
        med = [(t, float(np.median(col(t, k)))) for t in steps]
        out["e1"][k] = {"median_by_step": med}
        if not k.startswith("bias"):
            out["e1"][k]["first_over"] = {str(m): first_over(med, m) for m in MARKS_DRIFT}
    for t in steps:
        po, do = col(t, "pairs_off"), col(t, "dirs_off")
        out["e2"][str(t)] = {"readable": bool(OFF_FACTOR * rec["steps"][str(t)]["keep"] < 1),
                             "pairs_off_share": float(po.sum() / (PAIRS * po.size)),
                             "heads_with_a_pair_off": float(np.mean(po > 0)),
                             "dirs_off_share": float(do.sum() / (48 * do.size)),
                             "pair_ratio_min_median": float(np.median(col(t, "pair_ratio_min")))}
    for kind in ("qk", "ov"):
        z = [(t, float(np.median((col(t, f"sym_{kind}") - mean0) / sd0))) for t in steps]
        az = [(t, float(np.median(np.abs(col(t, f"sym_{kind}") - mean0) / sd0))) for t in steps]
        out["e3"][f"sym_{kind}"] = {"median_z_by_step": z, "median_abs_z_by_step": az,
                                    "first_abs_over": {str(m): first_over(az, m) for m in MARKS_Z}}
        out["e3"][f"real_{kind}"] = {"mean_by_step": [(t, float(col(t, f"real_{kind}").mean())) for t in steps],
                                     "null": nulls[kind]}
    for k in ("sr_qk", "sr_ov", "sr_dQ", "sr_dK", "sr_dV", "sr_dO"):
        out["e4"][k] = [(t, float(np.median(col(t, k)))) for t in steps]
    if rec["model"] == "pythia-410m":
        out["e4"]["members_contrast_1000_minus_256"] = members_contrast(col(256, "sr_ov"), col(1000, "sr_ov"), L, nh)
    return out


def read(out: Path, models: Sequence[str]) -> Dict:
    from core.records import write_record
    from tools.ts_weights import HUB
    res: Dict = {"design": "MATH_TRAINING_SYMMETRY.md §13", "code": code_sha(), "records": {}, "run_code": {},
                 "toy": toy(), "models": {}}
    if not res["toy"]["pass"]:
        raise TsError(f"the planted checks failed: {res['toy']}")
    for m in models:
        body = (out / f"{m}.json").read_bytes()
        res["records"][m] = hashlib.sha256(body).hexdigest()[:12]
        rec = json.loads(body)
        check_complete(rec, steps_of(m, HUB), f"{m}.json")
        nulls = {"qk": real_share_null(48, rec["d"]), "ov": real_share_null(64, rec["d"])}
        res["run_code"][m] = rec["code"]
        res["models"][m] = read_model(rec, nulls)
    # a mark never crossed is `null` in `first_over`, a real answer; the populated check is on the numbers
    res["medians"] = [v for m in res["models"].values() for x in m["e1"].values() for _, v in x["median_by_step"]]
    write_record(out / "reading.json", res, require=["medians"])
    return res


# ---------------------------------------------------------------- beside (post hoc, `/challenge-pr` on #494)

def rel_to_conserved(A: np.ndarray, B: np.ndarray, A0: np.ndarray, B0: np.ndarray, keep: float) -> Dict[str, float]:
    """E1's difference over the conserved quantity itself (‖Ψ_t − keep Ψ_0‖ / ‖keep Ψ_0‖), and the two things that set
    how it differs from δ: the sides' scale against the init's and ‖Ψ_0‖ against the scale."""
    P0, Pt, N = psi(A0, B0), psi(A, B), scale(A, B)
    return {"rel": float(np.linalg.norm(Pt - keep * P0) / (keep * np.linalg.norm(P0))),
            "scale_over_init": float(N / scale(A0, B0)), "psi0_over_scale": float(np.linalg.norm(P0) / N)}


def beside(model: str) -> Dict:
    from tools.ts_weights import HUB, Ckpt
    peak = PEAK[model]
    p0 = Ckpt(model, 0)
    L, nh = SHAPE[p0["gpt_neox.embed_in.weight"].shape[1]]
    key = lambda l, n: f"gpt_neox.layers.{l}.{n}"                                              # noqa: E731

    def layer(p, l):
        return (p[key(l, "attention.query_key_value.weight")], p[key(l, "attention.query_key_value.bias")],
                p[key(l, "attention.dense.weight")], p[key(l, "input_layernorm.weight")])

    init = [layer(p0, l) for l in range(L)]
    out: Dict = {}
    for t in steps_of(model, HUB):
        p, keep = Ckpt(model, t), math.exp(-2 * LAM * tau1(t, peak))
        rows: Dict[str, List[Dict]] = {"ov": [], "qk": []}
        for l in range(L):
            now = layer(p, l)
            for h in range(nh):
                f, f0 = head_factors(*now, nh, h), head_factors(*init[l], nh, h)
                rows["ov"].append(rel_to_conserved(f["V"], f["O"].T, f0["V"], f0["O"].T, keep))
                rows["qk"].append(rel_to_conserved(f["Q"][ROT:], f["K"][ROT:], f0["Q"][ROT:], f0["K"][ROT:], keep))
        out[str(t)] = {k: {n: float(np.median([r[n] for r in v])) for n in v[0]} for k, v in rows.items()}
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("toy", "run", "read", "beside"))
    ap.add_argument("models", nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    models = a.models or ["pythia-410m", "pythia-70m"]
    if a.cmd == "toy":
        r = toy()
        print(json.dumps(r, indent=1))
        return 0 if r["pass"] else 1
    if a.cmd == "run":
        r = toy()
        if not r["pass"]:
            raise TsError(f"the planted checks failed: {r}")
        a.out.mkdir(parents=True, exist_ok=True)
        for m in models:
            run(m, a.out)
        return 0
    if a.cmd == "beside":
        from core.records import write_record
        res = {"post_hoc": True, "code": code_sha(), "models": {m: beside(m) for m in models}}
        res["rel"] = [v[k]["rel"] for m in res["models"].values() for t, v in m.items() for k in ("ov", "qk") if t != "0"]
        write_record(a.out / "beside_rel.json", res, require=["rel"])
        for m, v in res["models"].items():
            for t, x in v.items():
                print(f"{m} {t:>6}: " + "  ".join(f"{k} rel {x[k]['rel']:.3f} (scale×{x[k]['scale_over_init']:.2f}, "
                                                  f"Ψ0/scale {x[k]['psi0_over_scale']:.2f})" for k in ("ov", "qk")))
        return 0
    r = read(a.out, models)
    for m, v in r["models"].items():
        print(f"== {m}")
        for k, x in v["e1"].items():
            if "first_over" in x:
                print(f"  E1 {k}: first median δ > 0.1 at {x['first_over']['0.1']}, > 0.5 at {x['first_over']['0.5']}; "
                      f"last {x['median_by_step'][-1][1]:.3f}")
        last = str(v["steps"][-1])
        print(f"  E2 at {last}: {v['e2'][last]}")
        for k, x in v["e3"].items():
            if k.startswith("sym"):
                print(f"  E3 {k}: median |z| > 3 at {x['first_abs_over']['3.0']}, > 33 at {x['first_abs_over']['33.0']}; "
                      f"last z {x['median_z_by_step'][-1][1]:+.1f}")
            else:
                print(f"  E3 {k}: null {x['null']['mean']:.4f} [{x['null']['q025']:.4f}, {x['null']['q975']:.4f}]; "
                      f"by step {[(t, round(s, 3)) for t, s in x['mean_by_step']][::4]}")
        if "members_contrast_1000_minus_256" in v["e4"]:
            print(f"  E4 members: {v['e4']['members_contrast_1000_minus_256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
