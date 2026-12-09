"""
trackC_writeup/c8ps2h.py — C8′ (s2⁸): is the window's switch the count of high-rate updates or the
high rate at update 262? (`design-C8ps2h.md`). The arm BKd158sk_R (1.58 at 257–260 and 262) is trained by
`c8ps2h_train.py` and checked, recorded and S-read through `c8ps1f.py`; this module reads R_skip
against (s1′h)'s BKd158w5_R and BKd158w6_R (their pinned S readings). ``r_skip`` is pure (tested in
`tests/test_trackC_c8ps2h.py`, with the design's calibration on w5's and w6's own items).

    python -m trackC_writeup.c8ps2h read --out "$METS_DATA/trackC/c8p/2026-12-09-s2h"      # CPU
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps1f as sf

ARM, W5, W6 = sf.SK, "BKd158w5_R", "BKd158w6_R"
DESIGN = "trackC_writeup/design-C8ps2h.md"
N_BOOT, SEED = 5000, 0
U262 = "update 262"
COUNT = "the count"
NOT_SEP = "not separated"


class C8ps2hRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps2h.py").read_bytes()).hexdigest()[:12]


def boot_ci(x: Sequence[float], n: int = N_BOOT, seed: int = SEED) -> list:
    """Percentile 95 % CI of the mean over items."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def r_skip(ok: bool, S_items: Sequence[float], S5: float, S6: float) -> dict:
    """The design's table: "update 262" if the CI's low end clears S5 and the mean is at or above the
    midpoint; "the count" if the CI's high end is below S6 and the mean is below it; else not separated."""
    if not S5 < S6:
        raise C8ps2hRefused(f"S5 {S5} is not below S6 {S6}")
    S = float(np.mean(S_items))
    ci = boot_ci(S_items)
    m = (S5 + S6) / 2
    if not ok:
        label = s1.CHECK_FAILED
    elif ci[0] > S5 and S >= m:
        label = U262
    elif ci[1] < S6 and S < m:
        label = COUNT
    else:
        label = NOT_SEP
    return {"R_skip": label, "S": S, "ci": ci, "S5": S5, "S6": S6, "mid": m,
            "frac_to_6": (S - S5) / (S6 - S5)}


def _log(arm: str) -> dict:
    d = {}
    for line in (sf.ROOTS[arm] / "train_log.jsonl").read_text().splitlines():
        j = json.loads(line)
        if "step" in j:
            d[j["step"]] = j
    return d


def read(a) -> int:
    from core.records import write_record
    from trackC_writeup import c8po as co
    out = Path(a.out).resolve()
    t = s1.BAR_TAU
    pins = sf.s_sha()
    raw = (out / "s" / ARM / "reading.json").read_bytes()    # hashed and parsed from the same bytes
    rs = json.loads(raw)
    if rs.get("arm") != ARM or rs.get("code") != sf.code_sha():
        raise C8ps2hRefused(f"{ARM}'s S reading: arm {rs.get('arm')}, code {rs.get('code')}")
    r5, r6 = (co._pinned(f"{sf.s_out(x)}/reading.json", pins[x]) for x in (W5, W6))
    S5, S6 = float(np.mean(r5["S"][W5][t])), float(np.mean(r6["S"][W6][t]))
    ok = bool(rs["pass"] and r5["pass"] and r6["pass"])
    res = r_skip(ok, rs["S"][ARM][t], S5, S6)
    logs = {x: _log(x) for x in (ARM, W5, W6)}
    beside = {x: {str(s): {"lr": logs[x][s]["lr"], "loss": logs[x][s]["loss"], "grad_norm": logs[x][s]["grad_norm"]}
                  for s in range(259, 267)} for x in logs}
    items = np.asarray(rs["S"][ARM][t])
    body = {"design": DESIGN, "code": code_sha(), "c8ps1f_code": sf.code_sha(), "tau": t, "pass": ok,
            "inputs": {"S_sk": hashlib.sha256(raw).hexdigest()[:12],
                       "S_w5": pins[W5], "S_w6": pins[W6]},
            **res, "frac_items_pos": float((items > 0).mean()),
            "beside_logs_259_266": beside}
    write_record(out / "skip.json", body, require=(("ci",),),
                 allow_constant={"inputs": "hashes", "pass": "one boolean"})
    print(json.dumps({k: body[k] for k in ("R_skip", "S", "ci", "S5", "S6", "mid", "frac_to_6", "frac_items_pos")}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="c8ps2h")
    ap.add_argument("cmd", choices=("read",))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return read(a)


if __name__ == "__main__":
    raise SystemExit(main())
