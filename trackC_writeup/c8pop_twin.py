"""
trackC_writeup/c8pop_twin.py — C8′ (o′)'s twin check (`/challenge-pr` on #468, finding 4): each arm B_K
is the twin of shares B_K's start and differs from it only in its 16-update window. Refusing; CPU,
logs only. A separate file so that `c8pop.code_sha`, which B_K's records carry, does not move.

Per arm in ``c8pop_rules.ARMS``: `meta.json`'s init is A0's 256; the logged loss at 257 (computed on the
256 weights, before any update) equals B_K's to ``LOSS0_TOL``; every logged lr after 256 is the peak
outside the window ``c8pop.WINDOW[arm] + 1 … + 16`` and one constant above the peak inside it. Beside,
described: the largest |loss − B_K's loss| over the late arm's updates before its window.
"""
from __future__ import annotations

import json
from pathlib import Path

from trackC_writeup import c8pop as cp
from trackC_writeup import c8pop_rules as rp

#: placed: the loss at 257 is one forward pass on identical weights and rows; the six logs agree to
#: the last printed digit, so any real difference in start shows orders of magnitude above this
LOSS0_TOL = 1e-9


class TwinRefused(RuntimeError):
    pass


def _log(root: Path) -> dict:
    return {r["step"]: r for r in cp._log(root) if "step" in r}


def twin_ok(arm: str, root: Path, bk_root: Path = cp.BK_ROOT) -> dict:
    meta = json.loads((root / "meta.json").read_text())
    if list(meta.get("init", [])[:2]) != ["A0", 256]:
        raise TwinRefused(f"{arm}: init {meta.get('init')}, not A0's 256")
    lg, bk = _log(root), _log(bk_root)
    d0 = abs(lg[257]["loss"] - bk[257]["loss"])
    if d0 > LOSS0_TOL:
        raise TwinRefused(f"{arm}: loss at 257 differs from B_K's by {d0:.2e}: not B_K's start")
    w = cp.WINDOW[arm]
    win = {s: lg[s]["lr"] for s in range(w + 1, w + 17)}
    out = [s for s in lg if s > 256 and s not in win and lg[s]["lr"] != cp.PEAK]
    if out or len(set(win.values())) != 1 or min(win.values()) <= cp.PEAK:
        raise TwinRefused(f"{arm}: lr off the peak outside its window at {out[:5]}, or a window "
                          f"{sorted(set(win.values()))} that is not one rate above the peak")
    pre = [s for s in range(257, w + 1) if s in bk]
    res = {"loss257_diff": d0, "window": [w + 1, w + 16], "window_lr": win[w + 1]}
    if pre:                            # only the late arm has updates before its window
        res["max_pre_window_loss_diff"] = max(abs(lg[s]["loss"] - bk[s]["loss"]) for s in pre)
    return res


def cm_sha() -> str:
    from trackC_writeup import c8pm as cm
    return cm.file_sha("trackC_writeup/c8pop_twin.py")


def all_twins() -> dict:
    from trackC_writeup import c8pm as cm
    return {a: twin_ok(a, cm.CKPT[a]) for a in rp.ARMS}


def main(argv=None) -> int:
    import argparse
    from core.records import write_record
    ap = argparse.ArgumentParser(prog="c8pop_twin")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = all_twins()
    write_record(Path(a.out) / "twins.json", {"code": cm_sha(), "twins": res, "tol": LOSS0_TOL},
                 require_each=(("twins",),), allow_constant={"twins": "identical starts give 0 at 257"})
    print(json.dumps({a: {"loss257_diff": v["loss257_diff"], "max_pre": v.get("max_pre_window_loss_diff")}
                      for a, v in res.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
