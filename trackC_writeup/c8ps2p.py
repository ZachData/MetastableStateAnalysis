"""
trackC_writeup/c8ps2p.py — C8′ (s2′): a rule on calming, read on every stored arm (`design-C8ps2p.md`).
The statistic is κ = the window mean of ln(‖g‖_arm / ‖g‖_twin), from the pre-clip gradient norm each
arm already logs; the bar b is the largest |ν| over eight same-recipe re-run pairs. CPU only.
Rules: ``tau_of``, ``label``, ``r_calm``, ``r_dose`` (tested in `tests/test_trackC_c8ps2p.py`).

    python -m trackC_writeup.c8ps2p calibrate --out <dir>   # U0: b, τ and the positive control only
    python -m trackC_writeup.c8ps2p read --out <dir>        # U1: the family, after calibrate
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

HDD = Path("/run/media/system/WDS_500/Mets_hdd_storage")
C4PDF = Path("/run/media/system/HDD_1TB/mets_data/c4pdf")
PEAK = 1e-3
EARLY, LATE = (257, 272), (289, 304)
SKIP = 5                                   # placed (on (s2)'s E): W_in drops the window's first five updates
COVER = (257, 320)
TAU_FLOOR = math.log(1.25)                 # placed: the label's floor; the bar 2b may raise it
START_TOL = 1e-3                           # placed: bf16 nondeterminism at a shared start

# name -> (path, order, factor, window or None)
RUNS: Dict[str, tuple] = {
    # twins
    "BK": (C4PDF / "BK", "1", 1.0, None),
    "BK_R": (HDD / "c8p/opp/BK_R", "R", 1.0, None),
    "BK_3": (HDD / "c8p/n2/BK_3", "3", 1.0, None),
    # early family
    "BKup": (HDD / "c8/u3/BKup_c1.5054", "1", 1.5054, EARLY),
    "BKM": (HDD / "c8p/h/BKM_c1.4227", "1", 1.4227, EARLY),
    "BKX": (HDD / "c8p/j/BKX_c1.3962", "1", 1.3962, EARLY),
    "BKR": (HDD / "c8p/m/BKR", "R", 1.5054, EARLY),
    "BKM_R": (HDD / "c8p/n1/BKM_R", "R", 1.4227, EARLY),
    "BKX_R": (HDD / "c8p/n1/BKX_R", "R", 1.3962, EARLY),
    "BKM_3": (HDD / "c8p/n2/BKM_3", "3", 1.4227, EARLY),
    "BKd146_3": (HDD / "c8p/p/BKd146_3", "3", 1.464, EARLY),
    "BKup_3": (HDD / "c8p/n2/BKup_3", "3", 1.5054, EARLY),
    "BKd158_3": (HDD / "c8p/p/BKd158_3", "3", 1.58, EARLY),
    # late family
    "BKL": (HDD / "c8p/u1f/BKL", "1", 1.5054, LATE),
    "BKL_R": (HDD / "c8p/n1/BKL_R", "R", 1.5054, LATE),
    "BKL_3": (HDD / "c8p/n2/BKL_3", "3", 1.5054, LATE),
    "BKLd158_3": (HDD / "c8p/pp/BKLd158_3", "3", 1.58, LATE),
    "BKLd170_3": (HDD / "c8p/pp/BKLd170_3", "3", 1.70, LATE),
    # re-runs (null pairs only) and (s2)'s runs (the positive control)
    "BK2": (HDD / "c8/u2/BK2", "1", 1.0, None),
    "BK_3b": (HDD / "c8p/pnull/BK_3", "3", 1.0, None),
    "s2T": (HDD / "c8p/s2/T", "3", 1.0, None),
    "BKD": (HDD / "c8p/h/BKD_c1.5054", "1", 1.5054, EARLY),
    "BKM_3b": (HDD / "c8p/pearly/BKM_3", "3", 1.4227, EARLY),
    "s2E": (HDD / "c8p/s2/E", "3", 1.58, EARLY),
    "BKL_u1": (HDD / "c8p/u1/BKL", "1", 1.5054, LATE),
    "BKLd170_3b": (HDD / "c8p/parm/BKLd170_3", "3", 1.70, LATE),
}
TWIN = {"1": "BK", "R": "BK_R", "3": "BK_3"}
FAMILY_E = ("BKup", "BKM", "BKX", "BKR", "BKM_R", "BKX_R", "BKM_3", "BKd146_3", "BKup_3", "BKd158_3")
FAMILY_L = ("BKL", "BKL_R", "BKL_3", "BKLd158_3", "BKLd170_3")
NULL_PAIRS = (("BK", "BK2"), ("BK_3", "BK_3b"), ("BK_3", "s2T"), ("BKup", "BKD"), ("BKM_3", "BKM_3b"),
              ("BKd158_3", "s2E"), ("BKL", "BKL_u1"), ("BKLd170_3", "BKLd170_3b"))
POSITIVE = ("s2E", "s2T")
DOSE_3 = ("BKM_3", "BKd146_3", "BKup_3", "BKd158_3")     # factor rising, S rising ((p))

CALM, LOUDER, LEVEL = "calm", "louder", "level"
EVERY = "replicates on every arm: early calms in its window, late does not"
MOST = "replicates on most arms"
BOTH = "both calm"
NOT_REP = "not replicated"
GROWS = "calm grows with the dose"
NOT_SHOWN = "not shown"
CHECK_FAILED = "descriptive (a check failed)"


class C8ps2pRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def w_in(window) -> tuple:
    return (window[0] + SKIP, window[1])


def w_after(window) -> tuple:
    return (window[1] + 1, window[1] + 16)


def w_spike(window) -> tuple:
    return (window[0], window[0] + SKIP - 1)


W_IN = (w_in(EARLY), w_in(LATE))           # (262, 272), (294, 304)


# ---------------------------------------------------------------- the rules (pure)

def kappa(a: Mapping[int, float], b: Mapping[int, float], w) -> float:
    """Mean of ln(a_t / b_t) over t in w (inclusive); refuses a missing, non-finite or non-positive value."""
    v = []
    for t in range(w[0], w[1] + 1):
        x, y = a.get(t), b.get(t)
        if x is None or y is None or not (np.isfinite(x) and np.isfinite(y)) or x <= 0 or y <= 0:
            raise C8ps2pRefused(f"g missing or not positive at {t}")
        v.append(math.log(x / y))
    return float(np.mean(v))


def tau_of(b: float) -> float:
    return max(TAU_FLOOR, 2.0 * b)


def label(k: float, tau: float) -> str:
    return CALM if k < -tau else LOUDER if k > tau else LEVEL


def r_calm(ok: bool, n_e: int, n_l: int, N_e: int = len(FAMILY_E), N_l: int = len(FAMILY_L)) -> str:
    if not ok:
        return CHECK_FAILED
    if n_e == N_e and n_l == 0:
        return EVERY
    if n_e >= N_e - 2 and n_l <= 1:
        return MOST
    if n_e >= N_e - 2:
        return BOTH
    return NOT_REP


def r_dose(ok: bool, ks: Sequence[float], b: float) -> str:
    """ks in rising factor order."""
    if not ok:
        return CHECK_FAILED
    strict = all(y < x for x, y in zip(ks, ks[1:]))
    return GROWS if strict and ks[-1] - ks[0] < -2.0 * b else NOT_SHOWN


def lr_ok(log: Mapping[int, Mapping], factor: float, window, span=COVER) -> bool:
    for t in range(span[0], span[1] + 1):
        want = PEAK * (factor if window is not None and window[0] <= t <= window[1] else 1.0)
        if t not in log or not math.isclose(log[t]["lr"], want, rel_tol=1e-9, abs_tol=0.0):
            return False
    return True


# ---------------------------------------------------------------- the logs

def load(name: str) -> Dict[int, dict]:
    p = RUNS[name][0] / "train_log.jsonl"
    out = {}
    for x in p.read_text().splitlines():
        if not x.strip():
            continue
        r = json.loads(x)
        if "step" in r:
            out[int(r["step"])] = r
    if not out:
        raise C8ps2pRefused(f"{p}: no update rows")
    return out


def g_of(log: Mapping[int, Mapping]) -> Dict[int, float]:
    return {t: float(r["grad_norm"]) for t, r in log.items()}


def inputs_sha(names: Sequence[str]) -> Dict[str, str]:
    return {n: hashlib.sha256((RUNS[n][0] / "train_log.jsonl").read_bytes()).hexdigest()[:12] for n in names}


# ---------------------------------------------------------------- U0: the bar and the positive control

def calibrate_body(logs: Mapping[str, Mapping[int, Mapping]]) -> dict:
    g = {n: g_of(lg) for n, lg in logs.items()}
    pairs = {}
    for a, b in NULL_PAIRS:
        pairs[f"{a}-{b}"] = {f"{w[0]}-{w[1]}": kappa(g[a], g[b], w) for w in W_IN}
    bar = max(abs(v) for d in pairs.values() for v in d.values())
    tau = tau_of(bar)
    pos = kappa(g[POSITIVE[0]], g[POSITIVE[1]], w_in(EARLY))
    lr = {n: lr_ok(logs[n], RUNS[n][2], RUNS[n][3]) for n in logs}
    return {"null_pairs": pairs, "b": bar, "tau": tau, "b_under_floor": bar < TAU_FLOOR / 2,
            "positive": {"kappa": pos, "pass": pos < -tau}, "lr_ok": lr}


def _logs(names) -> Dict[str, Dict[int, dict]]:
    return {n: load(n) for n in names}


CAL_NAMES = tuple(sorted({x for p in NULL_PAIRS for x in p} | set(POSITIVE)))


def write_calibration(out: Path, logs: Mapping[str, Mapping[int, Mapping]], inputs: Mapping[str, str]) -> dict:
    """The U0 record. ``null_pairs`` is required non-constant: identical re-run pairs would set b to 0
    without measuring a spread, and the writer refuses that (CodeRabbit on #473)."""
    from core.records import write_record
    body = calibrate_body(logs)
    rec = {"design": "trackC_writeup/design-C8ps2p.md", "unit": "U0", "code": code_sha(),
           "inputs": dict(inputs), **body}
    write_record(Path(out) / "calibration.json", rec, require=(("null_pairs",),),
                 allow_constant={"lr_ok": "every log is its recipe when it passes"})
    return body


def calibrate(a) -> int:
    body = write_calibration(Path(a.out), _logs(CAL_NAMES), inputs_sha(CAL_NAMES))
    print(json.dumps({k: body[k] for k in ("b", "tau", "b_under_floor", "positive")}))
    print(json.dumps({"lr_ok": all(body["lr_ok"].values())}))
    return 0


# ---------------------------------------------------------------- U1: the family

def read_body(logs: Mapping[str, Mapping[int, Mapping]], cal: Mapping) -> dict:
    g = {n: g_of(lg) for n, lg in logs.items()}
    tau, bar = cal["tau"], cal["b"]
    checks = {"lr": all(lr_ok(logs[n], RUNS[n][2], RUNS[n][3]) for n in logs),
              "lr_nulls": bool(cal["lr_ok"]) and all(cal["lr_ok"].values()),
              "positive": bool(cal["positive"]["pass"])}
    start = {}
    for n in FAMILY_E + FAMILY_L:
        tw = TWIN[RUNS[n][1]]
        d = {"g257_lnratio": math.log(g[n][257] / g[tw][257])}
        if RUNS[n][3] == LATE:
            d["pre_mean_abs_lnratio"] = float(np.mean([abs(math.log(g[n][t] / g[tw][t])) for t in range(257, 289)]))
        start[n] = d
    checks["start257"] = all(abs(d["g257_lnratio"]) <= START_TOL for d in start.values())
    checks["late_pre"] = all(d.get("pre_mean_abs_lnratio", 0.0) <= bar for d in start.values())
    ok = all(checks.values())
    arms = {}
    for n in FAMILY_E + FAMILY_L:
        _, order, factor, win = RUNS[n]
        tw = TWIN[order]
        k_in = kappa(g[n], g[tw], w_in(win))
        lg_n, lg_t = logs[n], logs[tw]
        loss_in = _loss_lnratio(lg_n, lg_t, w_in(win))
        arms[n] = {"order": order, "factor": factor, "timing": "early" if win == EARLY else "late",
                   "kappa_in": k_in, "label": label(k_in, tau),
                   "kappa_spike": kappa(g[n], g[tw], w_spike(win)),
                   "kappa_after": kappa(g[n], g[tw], w_after(win)),
                   "loss_lnratio_in": loss_in,
                   "loss_lnratio_spike": _loss_lnratio(lg_n, lg_t, w_spike(win)),
                   "loss_lnratio_after": _loss_lnratio(lg_n, lg_t, w_after(win)),
                   # absolute levels (beside; `/challenge-pr` on #473, finding 1): κ is a contrast with a
                   # twin whose own ‖g‖ falls ≈ 3× between the early and the late window
                   "g_geomean_in": _geomean(g[n], w_in(win)), "twin_g_geomean_in": _geomean(g[tw], w_in(win)),
                   "per_update_lnratio": {str(t): math.log(g[n][t] / g[tw][t]) for t in range(win[0], win[1] + 17)}}
    n_e = sum(arms[n]["label"] == CALM for n in FAMILY_E)
    n_l = sum(arms[n]["label"] == CALM for n in FAMILY_L)
    ks = [arms[n]["kappa_in"] for n in DOSE_3]
    # beside (design "Beside"; CodeRabbit on #473): each order's early arms in rising factor, κ_in
    dose_by_order = {o: [[n, arms[n]["factor"], arms[n]["kappa_in"]] for n in
                         sorted((m for m in FAMILY_E if RUNS[m][1] == o), key=lambda m: RUNS[m][2])]
                     for o in ("1", "R", "3")}
    return {"checks": checks, "pass": ok, "start": start, "tau": tau, "b": bar, "n_E": n_e, "n_L": n_l,
            "R_calm": r_calm(ok, n_e, n_l), "R_dose": r_dose(ok, ks, bar),
            "dose_3": {n: arms[n]["kappa_in"] for n in DOSE_3}, "dose_by_order": dose_by_order, "arms": arms}


def _incl(w) -> tuple:
    return (w[0], w[1] + 1)


def _loss_lnratio(a: Mapping[int, Mapping], b: Mapping[int, Mapping], w) -> float:
    return float(np.mean([math.log(a[t]["loss"] / b[t]["loss"]) for t in range(*_incl(w))]))


def _geomean(g: Mapping[int, float], w) -> float:
    return float(math.exp(np.mean([math.log(g[t]) for t in range(*_incl(w))])))


def read(a) -> int:
    from core.records import write_record
    out = Path(a.out)
    cf = out / "calibration.json"
    cal = json.loads(cf.read_text())
    if cal.get("code") != code_sha():
        raise C8ps2pRefused(f"{cf}: made by code {cal.get('code')}, not {code_sha()}; re-run calibrate")
    now = inputs_sha(CAL_NAMES)                     # CodeRabbit on #473: the bar's logs are the ones read now
    if cal.get("inputs") != now:
        changed = sorted(n for n in now if (cal.get("inputs") or {}).get(n) != now[n])
        raise C8ps2pRefused(f"{cf}: its input logs changed since calibrate ({changed}); re-run calibrate")
    names = sorted(set(FAMILY_E + FAMILY_L) | set(TWIN.values()))
    logs = _logs(names)
    body = read_body(logs, cal)
    rec = {"design": "trackC_writeup/design-C8ps2p.md", "unit": "U1", "code": code_sha(), "inputs": inputs_sha(names),
           "calibration_sha256": hashlib.sha256(cf.read_bytes()).hexdigest()[:12], **body}
    write_record(out / "reading.json", rec, require=(("arms",),),
                 allow_constant={"checks": "every check is True when it passes"})
    print(json.dumps({k: body[k] for k in ("checks", "pass", "tau", "b", "n_E", "n_L", "R_calm", "R_dose")}))
    print(json.dumps({n: [round(v["kappa_in"], 3), v["label"], round(v["kappa_after"], 3)] for n, v in body["arms"].items()}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8ps2p")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("calibrate", "read"):
        sub.add_parser(name).add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"calibrate": calibrate, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
