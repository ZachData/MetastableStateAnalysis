"""trackC_writeup/x19d_read.py — the 70m pilot's readouts P1–P4 (``design-X19d.md`` "The 70m pilot, frozen"), from
the logs and checkpoints. Written 2026-12-24, before the sweep and before any Pen update; the trainer
(``x19d_train.py``) hashes itself into its records and is not edited. CPU.

    python -m trackC_writeup.x19d_read [--arms Pi Pen]

It prints ``sweep.json``'s λ first (the design: read it before Pen's result), then P1–P4 per arm and, beside, each
arm's training loss against A0's on the same rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ROOT = HERE / "data" / "trackC" / "x19d"
A0 = Path("/run/media/system/HDD_1TB/mets_data/c4/A0")
UNTIL, LAST = 1000, range(985, 1001)           # P4: "losses are means over updates 985-1000"
HALF = range(485, 501)                         # A0's at 500
FROM_SHARE = 128                               # P1: Pen's median share at each saved step from here on
PEN_OVER_PI = 1.05                             # P4
BESIDE_AT = (64, 128, 256, 500, 750, 1000)     # paired training loss, 16-update means ending here


class X19dReadError(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- pure

def by_step(lines: Sequence[dict]) -> Dict[int, dict]:
    """The update records by step; a resumed segment's later record of a step wins (the earlier one was cut)."""
    out: Dict[int, dict] = {}
    for r in lines:
        if "step" in r:
            out[int(r["step"])] = r
    return out


def mean_loss(steps: Dict[int, dict], window: range) -> float:
    missing = [s for s in window if s not in steps]
    if missing:
        raise X19dReadError(f"{len(missing)} update(s) missing in {window.start}..{window.stop - 1}")
    return float(np.mean([steps[s]["loss"] for s in window]))


def seconds_per_update(lines: Sequence[dict]) -> float:
    """Median difference of ``wall_s`` between consecutive updates within a segment."""
    d, prev = [], None
    for r in lines:
        if "segment" in r:
            prev = None
        elif "step" in r and "wall_s" in r:
            if prev is not None and r["step"] == prev[0] + 1:
                d.append(r["wall_s"] - prev[1])
            prev = (r["step"], r["wall_s"])
    if not d:
        raise X19dReadError("no consecutive updates with wall_s")
    return float(np.median(d))


def p1_steps(save_steps: Sequence[int]) -> List[int]:
    """The saved steps P1 is asked at: from the trainer's schedule, not from what an arm happens to hold."""
    return sorted(s for s in save_steps if FROM_SHARE <= s <= UNTIL)


def p1_pen(pen: Dict[int, float], a0: Dict[int, float], at: Sequence[int]) -> Dict:
    """Pen's median repulsive share ≤ half of A0's at each of ``at``."""
    if not at or any(s not in pen or s not in a0 for s in at):
        raise X19dReadError(f"Pen or A0 lacks a saved step among {list(at)}")
    rows = {s: {"pen": pen[s], "a0": a0[s], "ok": bool(pen[s] <= 0.5 * a0[s])} for s in at}
    return {"steps": rows, "pass": all(r["ok"] for r in rows.values())}


def p1_pi(steps: Dict[int, dict], refusal) -> Dict:
    """K3 at every update up to the last one the pilot runs to: an arm still running has not passed."""
    eig = [r["min_eig_ratio"] for s, r in steps.items() if s <= UNTIL]
    done = bool(len(eig) == UNTIL)
    return {"updates": len(eig), "worst_min_eig_ratio": float(min(eig)), "done": done,
            "pass": bool(done and min(eig) >= -1e-6 and refusal is None)}


def p4(arm: str, arm_loss: float, a0_500: float, pi_loss: Optional[float] = None) -> Dict:
    out = {"loss_985_1000": arm_loss, "a0_485_500": a0_500, "below_a0_500": bool(arm_loss < a0_500)}
    out["pass"] = out["below_a0_500"]
    if arm == "Pen" and pi_loss is None:                # P4 has two parts for Pen: without Pi it cannot pass
        out.update(over_pi=None, **{"pass": False}, why="Pi has not reached the last window")
    elif arm == "Pen":
        out["over_pi"] = arm_loss / pi_loss
        out["pass"] = bool(out["pass"] and out["over_pi"] <= PEN_OVER_PI)
    return out


# ---------------------------------------------------------------- from disk

def lines_of(d: Path) -> List[dict]:
    return [json.loads(x) for x in (d / "train_log.jsonl").read_text().splitlines() if x.strip()]


def saved_shares(lines: Sequence[dict]) -> Dict[int, float]:
    return {int(r["shares_at"]): float(np.median(np.asarray(r["shares"]))) for r in lines if "shares_at" in r}


def a0_shares(steps: Sequence[int]) -> Dict[int, float]:
    """A0's median repulsive share at its checkpoints, by the trainer's own ``shares`` (CPU)."""
    import torch
    from transformers import GPTNeoXForCausalLM
    from core.models import from_pretrained_eager
    from trackC_writeup.x19d_train import shares
    out = {}
    for s in steps:
        m = from_pretrained_eager(GPTNeoXForCausalLM, str(A0 / "ckpt" / f"step{s}"), torch_dtype=torch.float32)
        out[s] = float(np.median(np.asarray(shares(m))))
    return out


def read_arm(arm: str, a0: Dict[int, dict]) -> Dict:
    from trackC_writeup import c4_train as ct
    from core import train_guard as tg
    d = ROOT / arm
    lines = lines_of(d)
    steps = by_step(lines)
    refusal = tg.refusal(d)
    out: Dict = {"last_step": max(steps), "refused": refusal, "log": hashlib.sha256(
        (d / "train_log.jsonl").read_bytes()).hexdigest()[:12]}
    losses = [steps[s]["loss"] for s in sorted(steps)]
    bad = ct.diverged(losses)
    finite = bool(np.all(np.isfinite(losses)))
    out["P2"] = {"diverged_at": bad, "finite": finite, "done": False, "pass": False}
    if refusal is None and max(steps) >= UNTIL:
        tg.check_readable(d, UNTIL)
        out["P2"].update(done=True, **{"pass": bool(bad is None and finite)})
    out["P3_s_per_update"] = seconds_per_update(lines)
    if arm == "Pi":
        out["P1"] = p1_pi(steps, refusal)
    out["beside_paired_loss"] = {str(s): [mean_loss(steps, range(s - 15, s + 1)), mean_loss(a0, range(s - 15, s + 1))]
                                 for s in BESIDE_AT if s <= max(steps)}
    out["_steps"], out["_lines"] = steps, lines
    return out


def read(arms: Sequence[str]) -> Dict:
    from core.records import write_record
    a0 = by_step(lines_of(A0))
    a0_500 = mean_loss(a0, HALF)
    res: Dict = {"design": "trackC_writeup/design-X19d.md", "code": code_sha(), "a0_485_500": a0_500,
                 "a0_985_1000": mean_loss(a0, LAST), "arms": {}}
    sw = ROOT / "sweep.json"
    res["sweep"] = json.loads(sw.read_text()) if sw.exists() else None
    for arm in arms:
        if (ROOT / arm / "train_log.jsonl").exists():
            res["arms"][arm] = read_arm(arm, a0)
    pen = res["arms"].get("Pen")
    if pen is not None and pen["last_step"] >= UNTIL:
        from trackC_writeup import c4_train as ct
        at = p1_steps(ct.SAVE_STEPS)
        pen["P1"] = p1_pen(saved_shares(pen["_lines"]), a0_shares(at), at)
    pi_loss = None                                        # read from Pi's log whatever --arms names
    if (ROOT / "Pi" / "train_log.jsonl").exists():
        pi = by_step(lines_of(ROOT / "Pi"))
        pi_loss = mean_loss(pi, LAST) if max(pi) >= UNTIL else None
    for arm, v in res["arms"].items():
        if v["last_step"] >= UNTIL:
            v["P4"] = p4(arm, mean_loss(v["_steps"], LAST), a0_500, pi_loss)
    for v in res["arms"].values():
        del v["_steps"], v["_lines"]
    res["values"] = [a0_500] + [v["P3_s_per_update"] for v in res["arms"].values()]
    write_record(ROOT / "pilot_reading.json", res, require=["values"])
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", nargs="*", default=["Pi", "Pen"])
    a = ap.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    res = read(a.arms)
    sw = res["sweep"]
    print("sweep:", None if sw is None else {k: sw[k] for k in sw if k in ("lam", "met")})
    print(f"A0 loss 485-500 {res['a0_485_500']:.3f}, 985-1000 {res['a0_985_1000']:.3f}")
    for arm, v in res["arms"].items():
        print(f"{arm}: to {v['last_step']}, {v['P3_s_per_update']:.1f} s/update, refused {v['refused']}")
        for k in ("P1", "P2", "P4"):
            if k in v:
                print(f"  {k}: {json.dumps(v[k])}")
        print("  beside, loss (arm, A0):", {s: [round(x, 3) for x in p] for s, p in v["beside_paired_loss"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
