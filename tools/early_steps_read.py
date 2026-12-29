"""
tools/early_steps_read.py — read ``tools/early_steps_sim.py``'s records against the predictions of
``docs/EARLY_STEPS.md`` §3 (P1-P6).

    python -m tools.early_steps_read DIR
"""
import json
import sys
from pathlib import Path

import numpy as np

from tools import early_steps_sim as sim
from tools import early_steps_theory as th

TOL = th.TOL
CKS = range(9)


def falls(E) -> int:
    """Transitions where E1 falls by more than 1e-3 of its value, summed over prompts."""
    return int(sum(((E[:, :-1] - E[:, 1:]) / np.abs(E[:, :-1]) > TOL).sum() for E in (np.asarray(E),)))


def load(d: Path):
    out = {}
    for f in sorted(d.glob("*.json")):
        r = json.loads(f.read_text())
        if len(r["checkpoints"]) == 9:
            out[(r["size"], r["arm"], r["seed"], r["zipf"])] = r
    return out


def theory(size: str, v2: bool = False):
    d, L = th.SHAPES[size]
    return [th.predict(d, L, tuple(CKS), ids=ids, propagate=v2) for ids in sim.eval_prompts()]


def main():
    recs = load(Path(sys.argv[1]))
    for size in th.SHAPES:
        full = [r for (s, a, _, z), r in recs.items() if s == size and a == "full" and z == 1.0]
        if not full:
            continue
        L = th.SHAPES[size][1]
        if any(r.get("peak_lr") != th.peak(*th.SHAPES[size]) for r in full):
            raise SystemExit(f"refusing: a {size} record was made at another peak rate, or does not say")
        rs = theory(size, "--v2" in sys.argv)
        D, cos = rs[0]["D"], rs[0]["cos_top"]
        print(f"\n== {size}: {len(full)} seeds")
        print("falls (7 prompts), mean over seeds, checkpoints 0..8")
        print("  measured  ", [round(float(np.mean([falls(r["checkpoints"][str(k)]["E"]) for r in full])), 2) for k in CKS])
        print("  predicted ", [round(float(sum(x["rows"][k]["exp_falls"] for x in rs)), 2) for k in CKS])
        print("  centred   ", [round(float(np.mean([falls(r["checkpoints"][str(k)].get("E_centred", r["checkpoints"][str(k)]["E"])) for r in full])), 2) for k in CKS] if all("E_centred" in r["checkpoints"]["0"] for r in full) else "not recorded")
        print("P1 shift norm, measured / tau D at states L/2, L-1")
        for k in (2, 4, 6, 8):
            m = np.mean([r["checkpoints"][str(k)]["shift_norm"] for r in full], axis=0)
            print(f"  ck {k}: {m[L // 2] / (th.tau(k, *th.SHAPES[size]) * D[L // 2]):.2f} {m[L - 1] / (th.tau(k, *th.SHAPES[size]) * D[L - 1]):.2f}")
        print(f"P2 cos(shift, s_top) at L/2, L-1; predicted {cos[L // 2]:.3f} {cos[L - 1]:.3f}")
        for k in (2, 4, 6, 8):
            m = np.mean([r["checkpoints"][str(k)]["shift_cos_top"] for r in full], axis=0)
            print(f"  ck {k}: {m[L // 2]:.3f} {m[L - 1]:.3f}")
        ov = rs[0]["overlap"]
        ag = [r["checkpoints"]["2"]["bias_sign_agree"] for r in full]
        print(f"P3 bias sign agreement, block 0 / last: measured {np.mean([a['0'] for a in ag]):.3f} "
              f"{np.mean([a[str(L - 1)] for a in ag]):.3f}; predicted "
              f"{1 - np.arccos(ov[0]) / np.pi:.3f} {1 - np.arccos(ov[-1]) / np.pi:.3f}")
        print("P5 RMSE of each block's dE at checkpoint k: D5 forecast, no change, ratio")
        for k in (2, 4, 5, 6, 8):
            err, null = [], []
            for r in full:
                d0 = np.diff(np.asarray(r["checkpoints"]["0"]["E"]), axis=1)
                dk = np.diff(np.asarray(r["checkpoints"][str(k)]["E"]), axis=1)
                for j, x in enumerate(rs):
                    row = x["rows"][k]
                    f = (d0[j] - row["mu"]) * row["keep"] + row["mu"] + row["push"]
                    err.append(f - dk[j])
                    null.append(d0[j] - dk[j])
            e, n = (float(np.sqrt(np.mean(np.square(v)))) for v in (err, null))
            print(f"  ck {k}: {e:.5f} {n:.5f} {e / n:.2f}")
    print("\nP6 arms (410m, falls at checkpoints 0, 4, 8)")
    for (s, a, seed, z), r in recs.items():
        if s == "410m" and seed == 0:
            E0, E8 = (np.asarray(r["checkpoints"][k]["E"]) for k in ("0", "8"))
            print(f"  {a:15s} z{z}: {[falls(r['checkpoints'][str(k)]['E']) for k in (0, 4, 8)]}; "
                  f"max relative change of E1 to 8: {float(np.max(np.abs(E8 / E0 - 1))):.2e}")


if __name__ == "__main__":
    main()
