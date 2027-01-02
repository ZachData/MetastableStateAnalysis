"""
X19t past 3072 (design-X19t4.md): the weak-decay toy, seeds 1-4, carried to 9216 steps to see whether the late
layer's turn reverses. ``x19t3.fit`` unchanged; CPU.

    python -m trackC_writeup.x19t4 train [--workers 4]     # finished runs are kept
    python -m trackC_writeup.x19t4 read
"""
import argparse
import json
import multiprocessing as mp
import os

import numpy as np

from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup import x19t, x19t3

OUT = x19t.OUT / "t4"
SEEDS = x19t.SEEDS
STEPS, WD = 9216, 0.01
MARKS = tuple(m for m in x19t3.MARKS) + tuple(range(3840, STEPS + 1, 768))
SHARED_AT, SHARED_TOL = 3072, 0.02      # the recorded H8L run's last step: the new run must pass through it


def code_sha() -> str:
    here = x19t.Path(__file__)
    return fingerprint(__file__, here.with_name("x19t3.py"), here.with_name("x19t.py"),
                       here.with_name("x19t_bulk.py"), here.with_name("c9_u2.py"))


def train_one(seed: int) -> str:
    import torch
    path = OUT / f"H8L_s{seed}.json"
    if path.exists() and json.loads(path.read_text())["code"] == code_sha():
        return f"{path.stem} (kept)"
    torch.set_num_threads(int(os.environ.get("X19T3_THREADS", "3")))
    points, _, _ = x19t3.fit("H8", seed, None, STEPS, WD, MARKS,
                             say=lambda s: print(f"H8L_s{seed} {s}", flush=True))
    write_record(path, {"seed": seed, "code": code_sha(), "steps": STEPS, "points": points}, require=("points",))
    return f"{path.stem} done"


def train(workers: int) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for msg in pool.imap_unordered(train_one, SEEDS):
            print(msg, flush=True)
    return 0


def word(finals, losses) -> str:
    if sum(x <= x19t3.LOSS_GATE for x in losses) < 3:
        return "not readable: the run stopped learning"
    if sum(x <= x19t3.TURN for x in finals) >= 3:
        return "holds"
    return "reversed" if sum(x >= x19t3.BACK for x in finals) >= 3 else "partly"


def last_e2(point) -> float:
    return float(np.median(point["e2"][-1]))


def read() -> int:
    recs = [json.loads((OUT / f"H8L_s{s}.json").read_text()) for s in SEEDS]
    if any(r["code"] != code_sha() for r in recs):
        raise x19t.Refused("a record is of another code")
    gaps = []
    for s, r in zip(SEEDS, recs):
        old = json.loads((x19t3.OUT / f"H8L_s{s}.json").read_text())["points"]
        a = last_e2(next(p for p in r["points"] if p["step"] == SHARED_AT))
        gaps.append(abs(a - last_e2(next(p for p in old if p["step"] == SHARED_AT))))
    if max(gaps) > SHARED_TOL:
        raise x19t.Refused(f"the run does not pass through the recorded step {SHARED_AT}: gaps {gaps}")
    finals = [last_e2(r["points"][-1]) for r in recs]
    losses = [r["points"][-1]["held_loss"] for r in recs]
    out = {"code": code_sha(), "shared_step_gap": gaps, "e2_last_layer": finals, "held_loss": losses,
           "bulk_last_layer": [r["points"][-1]["bulk"]["e2_rest"][-1] for r in recs],
           "path": {str(p["step"]): [last_e2(next(q for q in r["points"] if q["step"] == p["step"]))
                                     for r in recs] for p in recs[0]["points"]},
           "word": word(finals, losses)}
    write_record(OUT / "reading.json", out, require=("path",))
    print(out["word"], "E2", [round(x, 3) for x in finals], "loss", [round(x, 3) for x in losses], "gap",
          max(gaps))
    for k, v in out["path"].items():
        print(k, [round(x, 3) for x in v])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "read"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    return train(a.workers) if a.cmd == "train" else read()


if __name__ == "__main__":
    raise SystemExit(main())
