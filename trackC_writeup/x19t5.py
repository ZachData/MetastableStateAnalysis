"""
X19t5 (design-X19t5.md): the strong-decay toy (H8D, weight decay 1.0), seeds 1-4, carried to 9216 steps to see
whether its late layer's turn reverses as the weak-decay one did (x19t4). ``x19t3.fit`` and ``x19t4.word`` unchanged;
CPU.

    python -m trackC_writeup.x19t5 train [--workers 4]     # finished runs are kept
    python -m trackC_writeup.x19t5 read
"""
import argparse
import json
import multiprocessing as mp
import os

from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup import x19t, x19t3, x19t4

OUT = x19t.OUT / "t5"
SEEDS = x19t.SEEDS
STEPS, WD = x19t4.STEPS, 1.0
MARKS = x19t4.MARKS
SHARED_AT, SHARED_TOL = x19t4.SHARED_AT, x19t4.SHARED_TOL
RECORDED = "H8D"                 # the recorded decay-1.0 arm the new run must pass through at 3072


def code_sha() -> str:
    here = x19t.Path(__file__)
    return fingerprint(__file__, here.with_name("x19t4.py"), here.with_name("x19t3.py"),
                       here.with_name("x19t.py"), here.with_name("x19t_bulk.py"), here.with_name("c9_u2.py"))


def train_one(seed: int) -> str:
    import torch
    path = OUT / f"{RECORDED}_s{seed}.json"
    if path.exists() and json.loads(path.read_text())["code"] == code_sha():
        return f"{path.stem} (kept)"
    torch.set_num_threads(int(os.environ.get("X19T3_THREADS", "3")))
    points, _, _ = x19t3.fit("H8", seed, None, STEPS, WD, MARKS,
                             say=lambda s: print(f"{RECORDED}_s{seed} {s}", flush=True))
    write_record(path, {"seed": seed, "wd": WD, "code": code_sha(), "steps": STEPS, "points": points},
                 require=("points",))
    return f"{path.stem} done"


def train(workers: int) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for msg in pool.imap_unordered(train_one, SEEDS):
            print(msg, flush=True)
    return 0


def at(points, step):
    return next(p for p in points if p["step"] == step)


def read() -> int:
    import numpy as np
    recs = [json.loads((OUT / f"{RECORDED}_s{s}.json").read_text()) for s in SEEDS]
    if any(r["code"] != code_sha() or r.get("wd") != WD or r["steps"] != STEPS for r in recs):
        raise x19t.Refused("a record is of another code, decay or length")
    gaps = []
    for s, r in zip(SEEDS, recs):
        old = json.loads((x19t3.OUT / f"{RECORDED}_s{s}.json").read_text())
        if old["arm"] != RECORDED:
            raise x19t.Refused(f"{RECORDED}_s{s}.json is arm {old['arm']}")
        gaps.append(abs(x19t4.last_e2(at(r["points"], SHARED_AT)) - x19t4.last_e2(at(old["points"], SHARED_AT))))
    if max(gaps) > SHARED_TOL:
        raise x19t.Refused(f"the run does not pass through the recorded step {SHARED_AT}: gaps {gaps}")
    finals = [x19t4.last_e2(r["points"][-1]) for r in recs]
    losses = [r["points"][-1]["held_loss"] for r in recs]
    out = {"code": code_sha(), "wd": WD, "shared_step_gap": gaps, "e2_last_layer": finals, "held_loss": losses,
           "bulk_last_layer": [r["points"][-1]["bulk"]["e2_rest"][-1] for r in recs],
           "layer_medians_final": [[float(np.median(l)) for l in r["points"][-1]["e2"]] for r in recs],
           "path": {str(p["step"]): [x19t4.last_e2(at(r["points"], p["step"])) for r in recs]
                    for p in recs[0]["points"]},
           "held_path": {str(p["step"]): [at(r["points"], p["step"])["held_loss"] for r in recs]
                         for p in recs[0]["points"]},
           "word": x19t4.word(finals, losses)}
    write_record(OUT / "reading.json", out, require=("path",))
    print(out["word"], "E2", [round(x, 3) for x in finals], "loss", [round(x, 3) for x in losses], "gap",
          max(gaps))
    for k, v in out["path"].items():
        print(k, [round(x, 3) for x in v], [round(x, 3) for x in out["held_path"][k]])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "read"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    return train(a.workers) if a.cmd == "train" else read()


if __name__ == "__main__":
    raise SystemExit(main())
