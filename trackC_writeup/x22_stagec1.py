"""
X22 stage C at a natural dose (design-X22-stageC1.md): the toy's stage C at alpha = 1, with a third, sign-keeping
arm (every head's OV map times 1 + alpha) and a planted lr x 0.9 arm that says what "same" can see. x22_stagec's
functions, unchanged (its hash is in the records the 12-30 page cites); its gate's records are reused, checked.

Hardened over x22_stagec (CodeRabbit on #498): treatment arms refuse to train, and ``read`` refuses, without a
verified gate; every reused record is checked by code, dose and a recomputed step-0 loss; every new record carries the
token stream's digest and is checked on reuse; a record of other code, dose or inputs is refused, never overwritten.

    python -m trackC_writeup.x22_stagec1 check                 # reused records and inputs; step 0 of every arm
    python -m trackC_writeup.x22_stagec1 train [--workers 4]   # intact_s1 (known answer), lr09, sym, anti, keep
    python -m trackC_writeup.x22_stagec1 read
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os

import numpy as np

from core.record_load import RecordStale, fingerprint, load_record, sha256_file
from core.records import write_record
from trackC_writeup import x19t
from trackC_writeup import x22_stagec as c0

OUT = c0.OUT.parent / "stagec1"
OLD = c0.OUT
ALPHA = 1.0
SEEDS = c0.SEEDS
OLD_CODE = "9b3c3b47b8d3"                   # x22_stagec's fingerprint in the 12-30 records
OLD_GATE_SHA = "a25d46ad443d3cc062341ba392a2f92b4b228b422218f5ac729951dbd2dc95ca"   # reading_gate.json, cited
REUSED = ("intact", "null", "halflr")
#        arm: (edit at init, learning-rate factor)
NEW = {"lr09": (None, 0.9), "sym": ("sym", 1.0), "anti": ("anti", 1.0), "keep": ("keep", 1.0)}
KNOWN = ("intact", 1)                        # re-trained here; must equal the reused record
KNOWN_TOL = 1e-4                             # placed: held-out loss, same code path, seed and threads
PRESENT_MIN = 0.1                            # placed: sym's step-0 fall share over intact's, every seed
FRESH_ARMS = ("lr09", "sym", "anti", "keep")


def code_sha() -> str:
    here = x19t.Path(__file__)
    return fingerprint(__file__, here.with_name("x22_stagec.py"), here.with_name("x19t.py"),
                       here.with_name("c9_u2.py"))


def inputs() -> dict:
    """The token stream's digest, recomputed now and checked against prep.json's."""
    prep = json.loads((x19t.OUT / "prep.json").read_text())
    got = hashlib.sha256(np.load(x19t.OUT / "stream.npy").tobytes()).hexdigest()[:12]
    if got != prep["stream_sha256"]:
        raise x19t.Refused(f"stream.npy is {got}, prep.json says {prep['stream_sha256']}")
    return {"stream_sha256": got}


def edit(model, kind: str, alpha: float) -> None:
    """``sym``/``anti`` as x22_stagec's; ``keep`` scales every head's O by 1 + alpha, so its OV map gains alpha O V,
    the same Frobenius size as the others' added part, with the head's own sign."""
    import torch
    if kind in ("sym", "anti"):
        return c0.edit(model, kind, alpha)
    if kind != "keep":
        raise x19t.Refused(f"unknown edit {kind!r}")
    with torch.no_grad():
        for _, h, q, o, dh, d in c0.heads_of(model):
            o[:, h * dh:(h + 1) * dh] *= (1.0 + alpha)


def start(kind, seed: int):
    model = x19t.build(x19t.cfg("H8"), seed)
    if kind is not None:
        edit(model, kind, ALPHA)
    return model


def old_records() -> dict:
    """The reused arms' records, each checked by code and dose, and the gate by its cited sha256 and pass."""
    if c0.code_sha() != OLD_CODE:
        raise x19t.Refused(f"x22_stagec.py is now {c0.code_sha()}, the records {OLD_CODE}")
    if sha256_file(OLD / "reading_gate.json") != OLD_GATE_SHA:
        raise x19t.Refused("reading_gate.json is not the cited one")
    gate = json.loads((OLD / "reading_gate.json").read_text())
    if not gate["pass"] or gate["code"] != OLD_CODE:
        raise x19t.Refused("the reused gate did not pass, or is of other code")
    out = {}
    for arm in REUSED:
        recs = []
        for s in c0.ARMS[arm][1]:
            r = load_record(OLD / "runs" / f"{arm}_s{s}.json", expect={"code": OLD_CODE, "alpha": None, "arm": arm})
            if r is None:
                raise x19t.Refused(f"{arm}_s{s}.json missing")
            recs.append(r)
        out[arm] = recs
    return out


def step0_checks(old: dict) -> dict:
    """Known answers on the inputs: each reused record's step-0 held-out loss, recomputed from the same init and
    held-out batches now, equals the recorded one. And step 0 of every new arm (loss, fall share, layer E2)."""
    batches = c0.held_batches()
    gaps = {}
    for arm, recs in old.items():
        for r in recs:
            now = x19t.held_out_loss(start(None, r["seed"]), batches)
            gaps[f"{arm}_s{r['seed']}"] = abs(now - r["points"][0]["held_loss"])
    if max(gaps.values()) > KNOWN_TOL:
        raise x19t.Refused(f"a reused record's step-0 loss is not reproduced: {gaps}")
    arms = {}
    for arm, (kind, _) in {"intact": (None, 1.0), **NEW}.items():
        if arm == "lr09":
            continue
        rows = []
        for s in SEEDS:
            m = start(kind, s)
            rows.append({"seed": s, "held_loss": x19t.held_out_loss(m, batches),
                         "falls": c0.fall_share(m, batches), "ov_e2": c0.invariants(m)["ov_e2"]})
        arms[arm] = rows
    return {"reused_loss_gaps": gaps, "step0": arms}


def check() -> int:
    inp = inputs()
    out = {"code": code_sha(), "inputs": inp, "alpha": ALPHA, **step0_checks(old_records())}
    write_record(OUT / "check.json", out, require=("step0",),
                 allow_constant={"reused_loss_gaps": "an exact reproduction is all zeros",
                                 "step0": "a fall share may be 0"})
    print("reused step-0 loss gaps, max", max(out["reused_loss_gaps"].values()))
    for arm, rows in out["step0"].items():
        print(arm, "loss", [round(r["held_loss"], 3) for r in rows], "falls", [round(r["falls"], 3) for r in rows],
              "E2 by layer (seed 1)", [round(x, 2) for x in rows[0]["ov_e2"]])
    return 0


def checked() -> dict:
    """check.json, refused unless it is this code's, these inputs', and the treatment is present."""
    r = load_record(OUT / "check.json", expect={"code": code_sha(), "inputs": inputs(), "alpha": ALPHA})
    if r is None:
        raise x19t.Refused("no check.json: run `check` first")
    return r


def train_one(job) -> str:
    import torch
    arm, seed, inp = job
    kind, lr_factor = {"intact": (None, 1.0), **NEW}[arm]
    path = OUT / "runs" / f"{arm}_s{seed}.json"
    want = {"code": code_sha(), "alpha": ALPHA, "inputs": inp, "arm": arm, "seed": seed}
    try:
        if load_record(path, expect=want) is not None:
            return f"{path.stem} (kept)"
    except RecordStale as e:
        raise x19t.Refused(f"{e}; move it aside by hand, it is not overwritten") from e
    torch.set_num_threads(int(os.environ.get("X22C_THREADS", "3")))
    c = x19t.cfg("H8")
    model = start(kind, seed)
    model.train()
    src, batches = x19t.Source(c["data"], seed), c0.held_batches()
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], betas=(c["beta1"], c["beta2"]), eps=1e-8,
                            weight_decay=c["wd"])
    points, inv = [], {}
    for step in range(c0.STEPS + 1):
        if step % c0.EVERY == 0:
            points.append({"step": step, "held_loss": x19t.held_out_loss(model, batches)})
        if step in c0.CORE_MARKS:
            inv[str(step)] = c0.invariants(model)
            points[-1]["falls"] = c0.fall_share(model, batches)
            print(f"{path.stem} step {step}: held {points[-1]['held_loss']:.3f} falls {points[-1]['falls']:.3f}",
                  flush=True)
        if step == c0.STEPS:
            break
        for g in opt.param_groups:
            g["lr"] = lr_factor * x19t.lr_at(c, step)
        x = torch.from_numpy(src())
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=x, labels=x).loss
        loss.backward()
        opt.step()
        if not math.isfinite(float(loss.item())):
            raise x19t.Refused(f"{path.stem}: loss {float(loss.item())} at step {step}")
    write_record(path, {**want, "lr_factor": lr_factor, "points": points, "inv": inv},
                 require=("points", "inv"), allow_constant={"points": "a fall share may stay 0"})
    return f"{path.stem} done"


def present(chk: dict) -> list:
    """sym's step-0 fall share minus intact's, per seed."""
    return [a["falls"] - b["falls"] for a, b in zip(chk["step0"]["sym"], chk["step0"]["intact"])]


def train(workers: int) -> int:
    inp = inputs()
    old_records()                      # the gate, verified, before any treatment arm trains
    chk = checked()
    if min(present(chk)) < PRESENT_MIN:
        raise x19t.Refused(f"no treatment at alpha {ALPHA}: sym's fall share over intact's {present(chk)}")
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    jobs = [(KNOWN[0], KNOWN[1], inp)] + [(a, s, inp) for a in FRESH_ARMS for s in SEEDS]
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for msg in pool.imap_unordered(train_one, jobs):
            print(msg, flush=True)
    return 0


def load_new(arm: str, inp: dict) -> list:
    recs = []
    for s in SEEDS:
        r = load_record(OUT / "runs" / f"{arm}_s{s}.json",
                        expect={"code": code_sha(), "alpha": ALPHA, "inputs": inp, "arm": arm, "seed": s})
        if r is None:
            raise x19t.Refused(f"{arm}_s{s} not trained")
        recs.append(r)
    return recs


def verdict(pairs: dict) -> str:
    """The frozen rule (design-X22-stageC1.md): sym against anti and sym against keep, both."""
    two = [pairs["sym_vs_anti"], pairs["sym_vs_keep"]]
    if any(p["confounded"] for p in two):
        return "confounded by the loss at step 0"
    if all({p["words"]["T"], p["words"]["D"]} <= {"same", "less"} for p in two):
        return "against H-T"
    if all(p["words"] == {"T": "more", "D": "more"} for p in two):
        return "for H-T"
    return "split"


def read() -> int:
    inp = inputs()
    old = old_records()
    chk = checked()
    if min(present(chk)) < PRESENT_MIN:
        raise x19t.Refused(f"no treatment at alpha {ALPHA}")
    k = load_record(OUT / "runs" / f"{KNOWN[0]}_s{KNOWN[1]}.json",
                    expect={"code": code_sha(), "alpha": ALPHA, "inputs": inp, "arm": KNOWN[0], "seed": KNOWN[1]})
    ref = next(r for r in old["intact"] if r["seed"] == KNOWN[1])
    known_gap = max(abs(a["held_loss"] - b["held_loss"]) for a, b in zip(k["points"], ref["points"]))
    if known_gap > KNOWN_TOL:
        raise x19t.Refused(f"the re-trained intact_s1 differs from the reused one by {known_gap}")
    intact = old["intact"]
    scale = {key: float(np.mean([c0.travelled(r)[key] for r in intact])) for key in c0.travelled(intact[0])}
    base = c0.measures(intact, scale)
    bar = {key: max(float(np.ptp(v)), c0.BAR_FLOOR[key]) for key, v in base.items()}
    arms = {"intact": intact, **{a: load_new(a, inp) for a in FRESH_ARMS}}
    res = {}
    for x, y in (("lr09", "intact"), ("sym", "anti"), ("sym", "keep"), ("anti", "keep")):
        rx, ry = arms[x], arms[y]
        mx, my = c0.measures(rx, scale), c0.measures(ry, scale)
        loss0 = [r["points"][0]["held_loss"] - s["points"][0]["held_loss"] for r, s in zip(rx, ry)]
        res[f"{x}_vs_{y}"] = {"words": {key: c0.word(mx[key], my[key], bar[key]) for key in mx}, x: mx, y: my,
                              "loss0_gap": loss0,
                              "confounded": bool(sum(abs(v) > c0.LOSS0_SLACK for v in loss0) >= 2)}
        print(x, "against", y, res[f"{x}_vs_{y}"]["words"], "T", mx["T"], my["T"], "D",
              [round(v, 2) for v in mx["D"]], [round(v, 2) for v in my["D"]], "loss0 gap",
              [round(v, 3) for v in loss0])
    beside = {arm: {"T_at_beside": [c0.steps_to(r, c0.LOSS_BESIDE) for r in rs],
                    "end_held": [r["points"][-1]["held_loss"] for r in rs],
                    "falls": [[p["falls"] for p in r["points"] if "falls" in p] for r in rs],
                    "travelled": [c0.travelled(r) for r in rs],
                    "D_without_e2": [float(np.mean([t / scale[key] for key, t in c0.travelled(r).items()
                                                    if key != "ov_e2"])) for r in rs],
                    "e2_start": [r["inv"]["0"]["ov_e2"] for r in rs],
                    "e2_end": [r["inv"][str(c0.STEPS)]["ov_e2"] for r in rs]} for arm, rs in arms.items()}
    v = verdict(res)
    sees = res["lr09_vs_intact"]["words"]["T"] == "more"
    out = {"code": code_sha(), "inputs": inp, "alpha": ALPHA, "bar": bar, "scale": scale, "intact": base,
           "known_gap": known_gap, "present": present(chk), "pairs": res, "beside": beside, "verdict": v,
           "t_sees_lr09": sees,
           "reading": v + ("" if sees or v != "against H-T" else ", T blind to lr x 0.9")}
    write_record(OUT / "reading.json", out, require=("pairs",),
                 allow_constant={"pairs": "steps to a level are grid values", "intact": "grid values",
                                 "beside": "a fall share may be 0"})
    print("verdict:", out["reading"], "| known gap", known_gap)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "train", "read"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    return {"check": check, "read": read}[a.cmd]() if a.cmd != "train" else train(a.workers)


if __name__ == "__main__":
    raise SystemExit(main())
