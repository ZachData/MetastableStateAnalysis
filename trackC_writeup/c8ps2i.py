"""
trackC_writeup/c8ps2i.py — C8′ (s2⁹): does (s2′)'s calm go with the 1.58 switch? (`design-C8ps2i.md`).
CPU only, from stored training logs: κ_post = mean over 265–272 of ln(‖g‖_arm / ‖g‖_twin) on ten
short-window arms over orders R and 3, against each arm's pinned S. ``spearman``, ``r_cs`` and
``delta`` are pure (tested in `tests/test_trackC_c8ps2i.py`).

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    python -m trackC_writeup.c8ps2i read --out "$METS_DATA/trackC/c8p/2026-12-09-s2i"      # seconds
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8ps1 as s1

DESIGN = "trackC_writeup/design-C8ps2i.md"
HDD = s1.HDD
PEAK = 1e-3
W_POST = (265, 272)
W_SEEN = (262, 264)
W_WIN = (257, 261)
COVER = (257, 272)
BAR = -0.6, 0.6
CALM, LOUD, NONE = "calm goes with the excess", "louder goes with the excess", "not related"
R6 = tuple(range(257, 263))
#: arm -> (order, directory under HDD, high-rate updates, S reading (relative to DATA), its pin module)
ARMS: Dict[str, tuple] = {
    "BKd158q_R": ("R", "s1g/BKd158q_R", tuple(range(257, 261)), "c8ps1f"),
    "BKd158w5_R": ("R", "s1h/BKd158w5_R", tuple(range(257, 262)), "c8ps1f"),
    "BKd158sk_R": ("R", "s2h/BKd158sk_R", (257, 258, 259, 260, 262), "c8ps1f"),
    "BKd158w6_R": ("R", "s1h/BKd158w6_R", R6, "c8ps1f"),
    "BKd158w6b_R": ("R", "s1h/BKd158w6b_R", R6, "c8ps1f"),
    "BKd158h_R": ("R", "s1f/BKd158h_R", tuple(range(257, 265)), "c8ps1f"),
    "BKd158q_3": ("3", "s1i/BKd158q_3", tuple(range(257, 261)), "c8ps1i"),
    "BKd158w5_3": ("3", "s1i/BKd158w5_3", tuple(range(257, 262)), "c8ps1i"),
    "BKd158sk_3": ("3", "s1i/BKd158sk_3", (257, 258, 259, 260, 262), "c8ps1i"),
    "BKd158w6_3": ("3", "s1i/BKd158w6_3", R6, "c8ps1i"),
}
#: beside only: still at 1.58 through 272 (S from (s1′e) and (p))
BESIDE = {"BKd158_R": ("R", "s1e/BKd158_R", tuple(range(257, 273)), 5.61),
          "BKd158_3": ("3", "p/BKd158_3", tuple(range(257, 273)), 5.00)}
TWINS = {"R": "opp/BK_R", "3": "n2/BK_3"}
#: the arms with 1.58 at 262 (the switch-on cell) and those without
ON262 = tuple(a for a, v in ARMS.items() if 262 in v[2])
OFF262 = tuple(a for a in ARMS if a not in ON262)


class C8ps2iRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps2i.py").read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- the rules (pure)

def ranks(x: Sequence[float]) -> np.ndarray:
    """Ranks 1..n, ties averaged."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), float)
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) != len(y) or len(x) < 3:
        raise C8ps2iRefused(f"spearman: lengths {len(x)}, {len(y)}")
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        raise C8ps2iRefused("spearman: a constant input")
    return float(np.corrcoef(rx, ry)[0, 1])


def r_cs(ok: bool, rho: float) -> str:
    if not ok:
        return s1.CHECK_FAILED
    return CALM if rho <= BAR[0] else LOUD if rho >= BAR[1] else NONE


def kappa(a: Mapping[int, float], b: Mapping[int, float], w) -> float:
    v = []
    for t in range(w[0], w[1] + 1):
        x, y = a.get(t), b.get(t)
        if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)) or x <= 0 or y <= 0:
            raise C8ps2iRefused(f"‖g‖ missing or not positive at {t}")
        v.append(math.log(x / y))
    return float(np.mean(v))


def delta(k: Mapping[str, float], on: Sequence[str], off: Sequence[str]) -> float:
    return float(np.mean([k[a] for a in on]) - np.mean([k[a] for a in off]))


# ---------------------------------------------------------------- the logs and checks

def load(rel: str) -> Dict[int, dict]:
    p = HDD / rel / "train_log.jsonl"
    out = {}
    for x in p.read_text().splitlines():
        if x.strip():
            r = json.loads(x)
            if "step" in r:
                out[int(r["step"])] = r
    return out


def lr_ok(log: Mapping[int, Mapping], high: Sequence[int]) -> bool:
    for t in range(COVER[0], COVER[1] + 1):
        want = PEAK * (1.58 if t in high else 1.0)
        if t not in log or not math.isclose(log[t]["lr"], want, rel_tol=1e-9, abs_tol=0.0):
            return False
    return True


def pinned_S(arm: str) -> tuple:
    import importlib
    from trackC_writeup import c8po as co
    mod = ARMS[arm][3]
    pins = importlib.import_module(f"trackC_writeup.{mod}_pins").S_SHA
    if mod == "c8ps1f":
        from trackC_writeup import c8ps1f as sf
        rel = sf.s_out(arm) + "/reading.json"
    else:
        from trackC_writeup import c8ps1i as si
        rel = f"{si.OUT}/s/{arm}/reading.json"
    if not pins.get(arm):
        raise C8ps2iRefused(f"{arm}: no pinned S reading")
    r = co._pinned(rel, pins[arm])
    if r.get("arm") != arm:
        raise C8ps2iRefused(f"{rel}: arm {r.get('arm')}")
    return float(np.mean(r["S"][arm][s1.BAR_TAU])), pins[arm]


def read(a) -> int:
    from core.records import write_record
    out = Path(a.out).resolve()
    twins = {o: load(rel) for o, rel in TWINS.items()}
    g_tw = {o: {t: float(r["grad_norm"]) for t, r in lg.items()} for o, lg in twins.items()}
    checks, k_post, k_seen, k_win, S, pins, loss_post = {}, {}, {}, {}, {}, {}, {}
    for arm, (o, rel, high, _) in ARMS.items():
        lg = load(rel)
        g = {t: float(r["grad_norm"]) for t, r in lg.items()}
        checks[f"{arm}_lr"] = lr_ok(lg, high)
        checks[f"{arm}_g257"] = abs(math.log(g[257] / g_tw[o][257])) <= 1e-5
        k_post[arm] = kappa(g, g_tw[o], W_POST)
        k_seen[arm] = kappa(g, g_tw[o], W_SEEN)
        k_win[arm] = kappa(g, g_tw[o], W_WIN)
        loss_post[arm] = float(np.mean([math.log(lg[t]["loss"] / twins[o][t]["loss"])
                                        for t in range(W_POST[0], W_POST[1] + 1)]))
        S[arm], pins[arm] = pinned_S(arm)
    checks["twins_flat"] = all(lr_ok(lg, ()) for lg in twins.values())
    beside16 = {}
    for arm, (o, rel, high, s16) in BESIDE.items():
        lg = load(rel)
        g = {t: float(r["grad_norm"]) for t, r in lg.items()}
        checks[f"{arm}_lr"] = lr_ok(lg, high)
        beside16[arm] = {"S": s16, "kappa_265_272": kappa(g, g_tw[o], W_POST)}
    ok = bool(all(checks.values()))
    names = list(ARMS)
    rho = spearman([k_post[x] for x in names], [S[x] for x in names])
    per_order = {o: spearman([k_post[x] for x in names if ARMS[x][0] == o], [S[x] for x in names if ARMS[x][0] == o])
                 for o in ("R", "3")}
    body = {"design": DESIGN, "code": code_sha(), "pass": ok, "checks": checks, "tau": s1.BAR_TAU,
            "window": list(W_POST), "R_cs": r_cs(ok, rho), "rho": rho, "rho_per_order": per_order,
            "arms": {x: {"order": ARMS[x][0], "high": list(ARMS[x][2]), "S": S[x], "S_pin": pins[x],
                         "kappa_post": k_post[x], "kappa_262_264": k_seen[x], "kappa_257_261": k_win[x],
                         "ln_loss_ratio_post": loss_post[x]} for x in names},
            "delta_on_minus_off": delta(k_post, ON262, OFF262), "on262": list(ON262), "off262": list(OFF262),
            "rerun_pair_abs": abs(k_post["BKd158w6_R"] - k_post["BKd158w6b_R"]),
            "beside_16": beside16}
    write_record(out / "reading.json", body, require=(("arms",),),
                 allow_constant={"checks": "True when they pass", "pass": "one boolean"})
    print(json.dumps({"R_cs": body["R_cs"], "rho": round(rho, 3), "per_order": {k: round(v, 3) for k, v in per_order.items()},
                      "delta": round(body["delta_on_minus_off"], 3), "rerun": round(body["rerun_pair_abs"], 3),
                      "pass": ok}))
    for x in names:
        print(x, round(S[x], 2), round(k_post[x], 3), round(k_seen[x], 3), round(k_win[x], 3))
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="c8ps2i")
    ap.add_argument("cmd", choices=("read",))
    ap.add_argument("--out", required=True)
    return read(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
