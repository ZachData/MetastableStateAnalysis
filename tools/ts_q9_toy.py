"""tools/ts_q9_toy.py — X16 Q9's toy (``MATH_TRAINING_SYMMETRY.md`` §14): does the imbalance between each head's V and O
weights, with the function at init unchanged, move the step at which induction forms? CPU.

    python -m tools.ts_q9_toy pilot --opt sgd --lr 0.5            # balanced, seed 0, to choose the rate
    python -m tools.ts_q9_toy run [--out DIR]                     # every condition; resumes
    python -m tools.ts_q9_toy read [--out DIR]

The model is attention only, with no LayerNorm and no weight decay, so each head's loss sees (W_Q, W_K) only through
W_Q W_Kᵀ and (W_V, W_O) only through W_V W_O, and gradient flow conserves both Ψ (F1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

OUT = HERE / "data" / "ts" / "q9" / "2026-12-24"
V, HALF, D, NH, DH, L, BATCH = 32, 8, 64, 4, 16, 2, 64
SIGMA = 0.05                       # init sd of every matrix
ALPHAS = (0.25, 1.0, 4.0)          # W_V ← α W_V, W_O ← W_O / α
SEEDS = (0, 1, 2, 3, 4)
SPLIT_SEEDS = (5, 6, 7, 8, 9)      # balanced only: the planted null
PLANT_LR = 2.0                     # balanced seeds 0-4 at this multiple of the rate: the planted effect
ONSET = 0.5                        # onset: the second-half loss first below ONSET · ln V, and stays at the next check
EVERY, MAX_STEPS = 25, 60_000
LR: Dict[str, float] = {"sgd": 0.1, "adam": 1e-4}     # placed from balanced seed-0 pilots (§14)
EVAL_N = 256
CHECK_AT = 0.05                    # gate: median δ of Ψ_OV and Ψ_QK at onset under SGD (gradient-flow regime)


class Q9Error(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def init(seed: int, alpha: float):
    import torch
    g = torch.Generator().manual_seed(seed)

    def w(*shape):
        return (SIGMA * torch.randn(*shape, generator=g, dtype=torch.float64)).float()

    p = {"E": w(V, D) * (1.0 / SIGMA) * (1.0 / math.sqrt(D)), "P": w(2 * HALF, D) * (1.0 / SIGMA) / math.sqrt(D),
         "U": w(D, V)}
    for l in range(L):
        p[f"Q{l}"], p[f"K{l}"] = w(NH, D, DH), w(NH, D, DH)
        p[f"V{l}"], p[f"O{l}"] = w(NH, D, DH), w(NH, DH, D)
        p[f"V{l}"] *= alpha
        p[f"O{l}"] /= alpha
    for v in p.values():
        v.requires_grad_(True)
    return p


def forward(p, ids):
    import torch
    x = p["E"][ids] + p["P"][: ids.shape[1]]
    T = ids.shape[1]
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    atts = []
    for l in range(L):
        q = torch.einsum("btd,hde->bhte", x, p[f"Q{l}"])
        k = torch.einsum("btd,hde->bhte", x, p[f"K{l}"])
        a = torch.softmax((q @ k.transpose(-1, -2) / math.sqrt(DH)).masked_fill(mask, -math.inf), -1)
        val = a @ torch.einsum("btd,hde->bhte", x, p[f"V{l}"])
        x = x + torch.einsum("bhte,hed->btd", val, p[f"O{l}"])
        atts.append(a)
    return x @ p["U"], atts


def batch(rng: np.random.Generator, n: int = BATCH):
    import torch
    half = rng.integers(0, V, (n, HALF))
    return torch.from_numpy(np.concatenate([half, half], 1))


def second_loss(logits, ids):
    """Cross-entropy of predicting the next token at the second half's positions (the repeat)."""
    import torch.nn.functional as F
    lg = logits[:, HALF:-1].reshape(-1, V)
    return F.cross_entropy(lg, ids[:, HALF + 1:].reshape(-1))


def psi(p, l: int, kind: str):
    """(Ψ, scale) per head: Ψ_OV = VᵀV − O Oᵀ, Ψ_QK = QᵀQ − KᵀK; scale = ‖first‖² + ‖second‖²."""
    a, b = (p[f"V{l}"], p[f"O{l}"].transpose(1, 2)) if kind == "ov" else (p[f"Q{l}"], p[f"K{l}"])
    P = a.transpose(1, 2) @ a - b.transpose(1, 2) @ b
    return P, (a ** 2).sum((1, 2)) + (b ** 2).sum((1, 2))


def measures(p, p0_psi, ev) -> Dict:
    import torch
    with torch.no_grad():
        logits, atts = forward(p, ev)
        loss = float(second_loss(logits, ev))
        j = np.arange(HALF, 2 * HALF - 1)
        ind = [float(x) for a in atts for x in a[:, :, j, j - HALF + 1].mean((0, 2))]
        deltas = {}
        for kind in ("ov", "qk"):
            d = []
            for l in range(L):
                P, N = psi(p, l, kind)
                d += (torch.linalg.matrix_norm(P - p0_psi[(l, kind)]) / N).tolist()
            deltas[kind] = float(np.median(d))
        sr = []
        for l in range(L):
            M = p[f"V{l}"] @ p[f"O{l}"]
            s = torch.linalg.svdvals(M)
            sr += ((s ** 2).sum(-1) / s[:, 0] ** 2).tolist()
    return {"loss": loss, "ind": max(ind), "delta_ov": deltas["ov"], "delta_qk": deltas["qk"],
            "stable_rank_ov": [round(float(x), 3) for x in sr]}


def onset(curve: Sequence[Dict]) -> Optional[int]:
    """The first checked step whose loss is below ONSET·ln V and whose next check is too."""
    bar = ONSET * math.log(V)
    for a, b in zip(curve, curve[1:]):
        if a["loss"] < bar and b["loss"] < bar:
            return a["step"]
    return None


def train(seed: int, alpha: float, opt_name: str, lr: float, max_steps: int = MAX_STEPS) -> Dict:
    import torch
    torch.manual_seed(seed)
    p = init(seed, alpha)
    p0 = {(l, k): psi(p, l, k)[0].detach().clone() for l in range(L) for k in ("ov", "qk")}
    params = list(p.values())
    opt = (torch.optim.SGD(params, lr=lr) if opt_name == "sgd" else
           torch.optim.Adam(params, lr=lr))
    rng = np.random.default_rng(1000 + seed)
    ev = batch(np.random.default_rng(7), EVAL_N)
    curve: List[Dict] = [{"step": 0, **measures(p, p0, ev)}]
    t0, hits = time.time(), 0
    for s in range(1, max_steps + 1):
        ids = batch(rng)
        logits, _ = forward(p, ids)
        loss = second_loss(logits, ids)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if s % EVERY == 0:
            if not math.isfinite(loss.item()):              # before the SVDs, which raise on a non-finite matrix
                return {"curve": curve, "diverged_at": s, "onset": onset(curve), "seconds": round(time.time() - t0, 1)}
            m = {"step": s, **measures(p, p0, ev)}
            curve.append(m)
            hits = hits + 1 if m["loss"] < ONSET * math.log(V) else 0
            if hits >= 20:                                  # 500 steps past onset: enough
                break
    return {"curve": curve, "diverged_at": None, "onset": onset(curve), "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- the runs and the read

def conditions() -> List[tuple]:
    """(name, seed, alpha, opt, lr multiple)."""
    out = [(f"{o}|a{a}|s{s}", s, a, o, 1.0) for o in ("sgd", "adam") for a in ALPHAS for s in SEEDS]
    out += [(f"{o}|a1.0|s{s}", s, 1.0, o, 1.0) for o in ("sgd", "adam") for s in SPLIT_SEEDS]
    out += [(f"{o}|plant|s{s}", s, 1.0, o, PLANT_LR) for o in ("sgd", "adam") for s in SEEDS]
    return out


def run(out: Path, only: Optional[str] = None) -> None:
    from core.records import write_record
    if set(LR) != {"sgd", "adam"}:
        raise Q9Error("LR is not set: the design places it before the run")
    out.mkdir(parents=True, exist_ok=True)
    for name, seed, alpha, o, mult in conditions():
        if only and not name.startswith(only):
            continue
        p = out / (name.replace("|", "_") + ".json")
        if p.exists():
            if json.loads(p.read_text())["code"] != code_sha():
                raise Q9Error(f"{p} was made by other code")
            continue
        r = train(seed, alpha, o, LR[o] * mult)
        rec = {"name": name, "code": code_sha(), "seed": seed, "alpha": alpha, "opt": o, "lr": LR[o] * mult, **r}
        rec["losses"] = [c["loss"] for c in rec["curve"]]
        write_record(p, rec, require=["losses"])
        last = rec["curve"][-1]
        print(f"{name}: onset {r['onset']} loss {last['loss']:.3f} ind {last['ind']:.2f} δ_ov {last['delta_ov']:.3f} "
              f"[{r['seconds']}s]", flush=True)


def compare(a: Sequence[Optional[int]], base: Sequence[Optional[int]], cap: int = MAX_STEPS) -> Dict:
    """"faster" if every onset in ``a`` is before every one in ``base``, "slower" if every one is after, else "not
    shown"; a run that never formed counts as ``cap``."""
    x = [cap if v is None else v for v in a]
    y = [cap if v is None else v for v in base]
    word = "faster" if max(x) < min(y) else "slower" if min(x) > max(y) else "not shown"
    return {"word": word, "median_ratio": float(np.median(y) / np.median(x)), "onsets": x, "base": y}


def read(out: Path) -> Dict:
    from core.records import write_record
    recs = {}
    for name, *_ in conditions():
        p = out / (name.replace("|", "_") + ".json")
        rec = json.loads(p.read_text())
        if rec["code"] != code_sha():
            raise Q9Error(f"{p} was made by other code")
        recs[name] = rec
    res: Dict = {"design": "MATH_TRAINING_SYMMETRY.md §14", "code": code_sha(), "lr": LR, "opt": {}}
    for o in ("sgd", "adam"):
        on = lambda tag, seeds: [recs[f"{o}|{tag}|s{s}"]["onset"] for s in seeds]                   # noqa: E731
        base = on("a1.0", SEEDS)
        cell = {"planted_effect": compare(on("plant", SEEDS), base),
                "planted_null": compare(on("a1.0", SPLIT_SEEDS), base),
                "V_heavy": compare(on("a4.0", SEEDS), base), "O_heavy": compare(on("a0.25", SEEDS), base)}
        deltas = []
        for s in SEEDS:
            r = recs[f"{o}|a1.0|s{s}"]
            if r["onset"] is not None:
                c = next(c for c in r["curve"] if c["step"] == r["onset"])
                deltas.append(max(c["delta_ov"], c["delta_qk"]))
        cell["delta_at_onset"] = float(np.median(deltas)) if deltas else None
        gate = (cell["planted_effect"]["word"] == "faster" and cell["planted_null"]["word"] == "not shown"
                and (o != "sgd" or (cell["delta_at_onset"] is not None and cell["delta_at_onset"] <= CHECK_AT)))
        cell["gate"] = bool(gate)
        res["opt"][o] = cell
    res["ratios"] = [c[k]["median_ratio"] for c in res["opt"].values() for k in ("V_heavy", "O_heavy")]
    write_record(out / "reading.json", res, require=["ratios"])
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    import torch
    torch.set_num_threads(3)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("pilot", "run", "read"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--opt", choices=("sgd", "adam"), default="sgd")
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=MAX_STEPS)
    ap.add_argument("--only")
    a = ap.parse_args(argv)
    if a.cmd == "pilot":                                   # balanced, seed 0 only: no other condition is looked at
        r = train(0, 1.0, a.opt, a.lr, a.steps)
        for c in r["curve"][:: max(1, len(r["curve"]) // 12)] + [r["curve"][-1]]:
            print(f"  {c['step']:6d} loss {c['loss']:.3f} ind {c['ind']:.2f} δ {c['delta_ov']:.4f} {c['delta_qk']:.4f}")
        print(json.dumps({"opt": a.opt, "lr": a.lr, "onset": r["onset"], "seconds": r["seconds"],
                          "diverged_at": r["diverged_at"]}))
        return 0
    if a.cmd == "run":
        run(a.out, a.only)
        return 0
    res = read(a.out)
    for o, c in res["opt"].items():
        print(o, "gate", c["gate"], "δ at onset", c["delta_at_onset"],
              {k: (v["word"], round(v["median_ratio"], 2)) for k, v in c.items() if isinstance(v, dict)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
