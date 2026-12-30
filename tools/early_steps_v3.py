"""
tools/early_steps_v3.py — version 3's prospective test (``docs/EARLY_STEPS.md`` §9): three shapes unrun when it
was written, to checkpoint 12 (the runs before stopped at 8).

    python -m tools.early_steps_v3 freeze          # the predictions, from the init law alone
    python -m tools.early_steps_v3 read DIR        # measured beside predicted, with the pass/fail rows
    python -m tools.early_steps_v3 init-freeze     # initial falls against width and depth, predicted
    python -m tools.early_steps_v3 init            # ... measured on drawn weights
"""
import json
import sys
from pathlib import Path

import numpy as np

from tools import early_steps_sim as sim
from tools import early_steps_theory as th

SHAPES = ("w768L24", "w512L16", "w384L24")
CKS = tuple(range(13))


def predictions(size: str, v3: bool = True):
    d, L = th.SHAPES[size]
    return [th.predict(d, L, CKS, ids=ids, propagate=True, scramble=v3, common=v3) for ids in sim.eval_prompts()]


def half_checkpoint(falls) -> int:
    """The first checkpoint at which the count is at most half of checkpoint 0's (-1: never)."""
    return next((k for k, v in enumerate(falls) if v <= falls[0] / 2), -1)


def freeze() -> None:
    for size in SHAPES:
        L = th.SHAPES[size][1]
        rs = predictions(size)
        falls = [float(sum(x["rows"][k]["exp_falls"] for x in rs)) for k in CKS]
        print(f"\n== {size} (d, L) = {th.SHAPES[size]}")
        for name, l in (("L/2", L // 2), ("L-1", L - 1)):
            norm = [float(th.tau(k, *th.SHAPES[size]) * np.mean([x["rows"][k]["D"][l] for x in rs])) for k in CKS]
            cos = [float(np.mean([x["rows"][k]["cos_top"][l] for x in rs])) for k in CKS]
            print(f"  state {name}: shift norm at 2/4/6/8/10/12 " + " ".join(f"{norm[k]:.3f}" for k in (2, 4, 6, 8, 10, 12)))
            print(f"  state {name}: cos           at 2/4/6/8/10/12 " + " ".join(f"{cos[k]:.3f}" for k in (2, 4, 6, 8, 10, 12)))
        print("  expected falls 0..12", [round(v, 2) for v in falls], "half by", half_checkpoint(falls))


def falls_of(E, tol: float = th.TOL) -> int:
    E = np.asarray(E)
    return int((((E[:, :-1] - E[:, 1:]) / E[:, :-1]) > tol).sum())


# ── the initial falls against width and depth (forward passes only) ─────────
#: (d, L, draws): two families at fixed d/L, and depth varied at fixed width
FAMILIES = ((256, 6, 60), (512, 12, 40), (768, 18, 20), (1024, 24, 8),       # d/L = 42.7
            (128, 8, 60), (256, 16, 40), (384, 24, 20))                       # d/L = 16
INIT_TOLS = (1e-3, 1e-5)


def register(d: int, L: int) -> str:
    name = f"init{d}x{L}"
    th.SHAPES[name], sim.HEADS[name] = (d, L), max(d // 64, 1)
    return name


def init_predicted(d: int, L: int, tol: float) -> float:
    total = 0.0
    for ids in sim.eval_prompts():
        Gs = th.recursion(d, L, ids)
        for l, (mu, sd) in enumerate(th.noise(d, L, Gs)):
            total += th.xs.phi((-tol * th.xs.e1(Gs[l]) - mu) / sd)
    return float(total)


def init_freeze() -> None:
    for d, L, _ in FAMILIES:
        v = {t: init_predicted(d, L, t) for t in INIT_TOLS}
        print(f"d={d} L={L} d/L={d / L:.1f}: expected falls at 1e-3 {v[1e-3]:.2f} ({v[1e-3] / L:.4f} a block), "
              f"at 1e-5 {v[1e-5]:.2f} ({v[1e-5] / L:.4f} a block)", flush=True)


def init_measure() -> None:
    prompts = sim.eval_prompts()
    for d, L, n in FAMILIES:
        name = register(d, L)
        counts = {t: [] for t in INIT_TOLS}
        for seed in range(n):
            m = sim.build(name, 100 + seed).eval()
            E = [[sim.e1(x) for x in sim.states_of(m, ids)] for ids in prompts]
            for t in INIT_TOLS:
                counts[t].append(falls_of(E, t))
        row = "; ".join(f"at {t:g} {np.mean(c):.2f} +- {np.std(c, ddof=1) / np.sqrt(n):.2f} "
                        f"({np.mean(c) / L:.4f} a block)" for t, c in counts.items())
        print(f"d={d} L={L} d/L={d / L:.1f}, {n} draws: {row}", flush=True)


def read(folder: Path) -> None:
    for size in SHAPES:
        L = th.SHAPES[size][1]
        recs = [json.loads(f.read_text()) for f in sorted(folder.glob(f"{size}_full_s*_z1.0.json"))]
        recs = [r for r in recs if len(r["checkpoints"]) == len(CKS)]
        if not recs:
            continue
        rs, r2 = predictions(size), predictions(size, v3=False)
        print(f"\n== {size}: {len(recs)} seeds")
        for name, l in (("L/2", L // 2), ("L-1", L - 1)):
            ratio, ratio2, cm, cp = [], [], [], []
            for k in (2, 4, 6, 8, 10, 12):
                m = np.mean([r["checkpoints"][str(k)]["shift_norm"][l] for r in recs])
                ratio.append(m / (th.tau(k, *th.SHAPES[size]) * np.mean([x["rows"][k]["D"][l] for x in rs])))
                ratio2.append(m / (th.tau(k, *th.SHAPES[size]) * np.mean([x["D"][l] for x in r2])))
                cm.append(np.mean([r["checkpoints"][str(k)]["shift_cos_top"][l] for r in recs]))
                cp.append(np.mean([x["rows"][k]["cos_top"][l] for x in rs]))
            f = lambda v: " ".join(f"{x:.3f}" for x in v)                          # noqa: E731
            print(f"  state {name} norm measured/v3 {f(ratio)}   (v2 {f(ratio2)})")
            print(f"  state {name} cos measured     {f(cm)}\n  state {name} cos v3           {f(cp)}")
            print(f"  R1 {name}: {'pass' if all(0.8 <= x <= 1.25 for x in ratio) else 'fail'}"
                  + (f"   R2: {'pass' if max(abs(np.subtract(cm, cp))) <= 0.08 else 'fail'}; "
                     f"R3: {'pass' if cm[-1] > cm[0] else 'fail'}" if name == "L-1" else ""))
        meas = [float(np.mean([falls_of(r["checkpoints"][str(k)]["E"]) for r in recs])) for k in CKS]
        pred = [float(sum(x["rows"][k]["exp_falls"] for x in rs)) for k in CKS]
        h, hp = half_checkpoint(meas), half_checkpoint(pred)
        print("  falls measured ", [round(v, 2) for v in meas])
        print("  falls predicted", [round(v, 2) for v in pred])
        print(f"  R4: {'pass' if meas[8] <= 0.5 and abs(h - hp) <= 1 else 'fail'} (half by {h}, predicted {hp})")
        ratios = {}
        for k in (6, 8):
            err, null = [], []
            for r in recs:
                d0 = np.diff(np.asarray(r["checkpoints"]["0"]["E"]), axis=1)
                dk = np.diff(np.asarray(r["checkpoints"][str(k)]["E"]), axis=1)
                for j, x in enumerate(rs):
                    row = x["rows"][k]
                    err.append((d0[j] - row["mu"]) * row["keep"] + row["mu"] + row["push"] - dk[j])
                    null.append(d0[j] - dk[j])
            ratios[k] = float(np.sqrt(np.mean(np.square(err)) / np.mean(np.square(null))))
        print(f"  R5: {'pass' if max(ratios.values()) <= 0.5 else 'fail'} (RMSE ratio {ratios})")


if __name__ == "__main__":
    if sys.argv[1] == "read":
        read(Path(sys.argv[2]))
    else:
        {"freeze": freeze, "init-freeze": init_freeze, "init": init_measure}[sys.argv[1]]()
