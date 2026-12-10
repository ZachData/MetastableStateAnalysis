"""S4′ U1, the harness's known answer (iv) (design-S4p.md "Units and budget", frozen 2026-12-10, Blocked 224):
Tu2's induction rises within a factor 2 of R2's 14146.

The date is the design's "Induction's date": Q1′'s rule on the prefix-matching score, no gate
(m₃ the running median of 3 over grid steps, P = max m₃, the rise the first grid step with m₃ ≥ P/2;
"no rise" if P < 0.1 or the rise is the first grid step), read on the run's own checkpoint grid from
the trainer's log (`prefix_max`, `s4p_train.probe`). Written 2026-12-10 before Tu2 trained.

Calibration (`calibrate`): on R2's stored S4 induction records (117 steps) the rule reads 14146, as S4's
half-rise on its window does.

    python -m trackS_subspace.s4p_known4 calibrate
    python -m trackS_subspace.s4p_known4 read --run <Tu2 run dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from trackS_subspace import s4

R2_DATE = 14146
FACTOR = 2.0
P_MIN = 0.1
R2_INDUCTION = Path("/run/media/system/HDD_1TB/mets_data/trackS/s4/2026-11-08-u1/R2/induction")


class Known4Refused(RuntimeError):
    pass


def date(v: Sequence[float], g: Sequence[int]) -> dict:
    r = s4.rise_fall(v, g)
    if r["peak"] < P_MIN:
        r.update(rise=None, no_rise=True, why="peak below 0.1")
    return r


def verdict(rise, ref: int = R2_DATE, factor: float = FACTOR) -> bool:
    return rise is not None and ref / factor <= rise <= ref * factor


def calibrate(root: Path = R2_INDUCTION) -> dict:
    steps = sorted(int(f.stem[4:]) for f in root.glob("step*.json"))
    if len(steps) < 100:
        raise Known4Refused(f"{root}: {len(steps)} steps")
    pm = [json.loads((root / f"step{s}.json").read_text())["prefix_max"] for s in steps]
    r = date(pm, steps)
    if r["rise"] != R2_DATE:
        raise Known4Refused(f"the rule reads R2's rise at {r['rise']}, not {R2_DATE}")
    return {"n_steps": len(steps), **r}


def read(run: Path) -> dict:
    from core.records import write_record
    from trackS_subspace import s4p_train as t
    cfg = json.loads((run / "config.json").read_text())
    if cfg.get("arm") != "Tu2" or cfg.get("loss") != "plain":
        raise Known4Refused(f"{run} is {cfg.get('arm')} / {cfg.get('loss')}, not Tu2 / plain")
    done = json.loads((run / "done.json").read_text()) if (run / "done.json").exists() else {}
    if int(done.get("upto", -1)) != int(cfg["steps"]):
        raise Known4Refused(f"{run}: done.json says {done.get('upto')}, not {cfg['steps']}")
    rows = {}
    for line in (run / "log.jsonl").read_text().splitlines():
        x = json.loads(line)
        rows[int(x["step"])] = x           # a resumed segment may repeat a step: the last write wins
    g = [s for s in t.ckpt_grid(int(cfg["steps"])) if s in rows]
    if len(g) != len(t.ckpt_grid(int(cfg["steps"]))):
        raise Known4Refused(f"{run}: {len(g)} of {len(t.ckpt_grid(int(cfg['steps'])))} grid steps logged")
    pm = [float(rows[s]["prefix_max"]) for s in g]
    r = date(pm, g)
    res = {"design": "trackS_subspace/design-S4p.md", "known_answer": "(iv)", "run": str(run),
           "trainer_sha": cfg.get("trainer_sha"), "steps": cfg["steps"], "ref": R2_DATE, "factor": FACTOR,
           "band": [R2_DATE / FACTOR, R2_DATE * FACTOR], **r, "pass": verdict(r["rise"]),
           "calibration": calibrate(),
           "beside": {"heldout_last": rows[g[-1]].get("heldout"), "prefix_max_last": pm[-1],
                      "prefix_argmax_last": rows[g[-1]].get("prefix_argmax")}}
    write_record(run / "known4.json", res, require=(("pass",),))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("calibrate", "read"))
    ap.add_argument("--run")
    a = ap.parse_args(argv)
    out = calibrate() if a.cmd == "calibrate" else read(Path(a.run))
    print(json.dumps({k: v for k, v in out.items() if k != "calibration"}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
