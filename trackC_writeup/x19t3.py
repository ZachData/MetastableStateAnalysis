"""
X19t'' (design-X19t3.md): the toy with only attention's mean output used by the loss, and at 3072 steps under weak
and strong weight decay. CPU; model, data and schedule are x19t's.

    python -m trackC_writeup.x19t3 known                  # the detached case moves nothing
    python -m trackC_writeup.x19t3 train [--workers 2]    # resumes; finished runs are kept
    python -m trackC_writeup.x19t3 read
"""
import argparse
import json
import math
import multiprocessing as mp
import os

import numpy as np

from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup import x19t
from trackC_writeup.x19t_bulk import layer_medians

OUT = x19t.OUT / "t3"
SEEDS = x19t.SEEDS
#        arm: (data's arm in x19t, hook, steps, weight decay)
ARMS = {"H8_mean": ("H8", "mean", 768, 0.01), "BIG_mean": ("BIG", "mean", 768, 0.01),
        "H8L": ("H8", None, 3072, 0.01), "H8D": ("H8", None, 3072, 1.0)}
MARKS = (0, 64, 128, 256, 384, 512, 768, 1500, 2000, 3072)
TURN, NO_TURN, BACK, LOSS_GATE = 0.25, 0.4, 0.5, 5.08


def hook_attention(model, how: str | None):
    """Replace every layer's attention output (the output projection's result) in forward and backward."""
    if how is None:
        return
    def f(module, args, out):
        if how == "mean":
            return out.mean(dim=(0, 1), keepdim=True).expand_as(out)
        return out.detach()
    for layer in model.gpt_neox.layers:
        layer.attention.dense.register_forward_hook(f)


def moved(C: np.ndarray, C0: np.ndarray) -> float:
    return float(np.linalg.norm(C[-1] - C0[-1]) / np.linalg.norm(C0[-1]))


def fit(arm: str, seed: int, how: str | None, steps: int, wd: float, marks, say=None):
    import torch
    c = {**x19t.cfg(arm), "wd": wd}
    model = x19t.build(c, seed)
    model.train()
    hook_attention(model, how)
    src, fixed = x19t.Source(c["data"], seed), x19t.Source(c["data"], 10_000)
    held = [fixed() for _ in range(2)]
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], betas=(c["beta1"], c["beta2"]), eps=1e-8,
                            weight_decay=wd)
    C0, points = None, []
    for step in range(steps + 1):
        if step in marks:
            C = x19t.cores(model)
            C0 = C.copy() if C0 is None else C0
            points.append({"step": step, "e2": x19t.e2_heads(C).tolist(), "bulk": layer_medians(C),
                           "moved_last": moved(C, C0), "held_loss": x19t.held_out_loss(model, held)})
            if say:
                say(f"step {step}: last-layer E2 {np.median(points[-1]['e2'][-1]):.3f} held "
                    f"{points[-1]['held_loss']:.3f}")
        if step == steps:
            break
        for g in opt.param_groups:
            g["lr"] = x19t.lr_at(c, step)
        x = torch.from_numpy(src())
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=x, labels=x).loss
        out.backward()
        opt.step()
        if not math.isfinite(float(out.item())):
            raise x19t.Refused(f"{arm} seed {seed}: loss {float(out.item())} at step {step}")
    return points, C0, x19t.cores(model)


def code_sha() -> str:
    here = x19t.Path(__file__)
    return fingerprint(__file__, here.with_name("x19t.py"), here.with_name("x19t_bulk.py"),
                       here.with_name("c9_u2.py"))


def known() -> int:
    _, C0, C = fit("H8", 1, "detach", 20, 0.01, (0,))
    if not np.array_equal(C, C0):
        raise x19t.Refused("the detached case moved attention's weights")
    print("known answer: detached attention did not move")
    return 0


def train_one(job) -> str:
    import torch
    name, seed = job
    arm, how, steps, wd = ARMS[name]
    path = OUT / f"{name}_s{seed}.json"
    if path.exists() and json.loads(path.read_text())["code"] == code_sha():
        return f"{path.stem} (kept)"
    torch.set_num_threads(int(os.environ.get("X19T3_THREADS", "3")))
    marks = [m for m in MARKS if m <= steps]
    points, _, _ = fit(arm, seed, how, steps, wd, marks, say=lambda s: print(f"{name}_s{seed} {s}", flush=True))
    write_record(path, {"arm": name, "seed": seed, "code": code_sha(), "steps": steps, "points": points},
                 require=("points",))
    return f"{path.stem} done"


def train(workers: int) -> int:
    known()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(n, s) for n in ARMS for s in SEEDS]           # ARMS lists part A first: the short runs finish early
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for msg in pool.imap_unordered(train_one, jobs):
            print(msg, flush=True)
    return 0


def word(name: str, finals: list[float], losses: list[float]) -> str:
    n = lambda test: sum(test(x) for x in finals) >= 3                        # noqa: E731
    if ARMS[name][1] == "mean":
        return "turns" if n(lambda x: x <= TURN) else "does not turn" if n(lambda x: x >= NO_TURN) else "mixed"
    if sum(x <= LOSS_GATE for x in losses) < 3:
        return "not readable: decay stopped learning"
    return "holds" if n(lambda x: x <= TURN) else "reversed" if n(lambda x: x >= BACK) else "partly"


def read() -> int:
    res = {}
    for name in ARMS:
        recs = [json.loads((OUT / f"{name}_s{s}.json").read_text()) for s in SEEDS]
        if any(r["code"] != code_sha() for r in recs):
            raise x19t.Refused(f"{name}: a record is of another code")
        last = [r["points"][-1] for r in recs]
        finals = [float(np.median(p["e2"][-1])) for p in last]
        losses = [p["held_loss"] for p in last]
        res[name] = {"e2_last_layer": finals, "bulk_last_layer": [p["bulk"]["e2_rest"][-1] for p in last],
                     "moved_last": [p["moved_last"] for p in last], "held_loss": losses,
                     "word": word(name, finals, losses)}
        print(name, res[name]["word"], "E2", [round(x, 2) for x in finals], "bulk",
              [round(x, 2) for x in res[name]["bulk_last_layer"]], "moved",
              [round(x, 2) for x in res[name]["moved_last"]], "loss", [round(x, 2) for x in losses])
    write_record(OUT / "reading.json", {"arms": res, "code": code_sha()}, require=("arms",))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["known", "train", "read"])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    return {"known": known, "train": lambda: train(a.workers), "read": read}[a.cmd]()


if __name__ == "__main__":
    raise SystemExit(main())
