"""
trackC_writeup/c8ps3v_train.py — C8′ (s3v)'s runs (`design-C8ps3v.md`): weights against Adam's state.
On the third order (``c8pm_train.order(2)``) with BK_3's recipe (its ``meta.json`` checked in
``check_recipe``), Adam's whole state (m, v, step) is swapped between the 256 and 288 states with the
weights kept, each with and without 1.58 × the peak over the 16 updates after its start. A copy of
`c8ps1i_train.py`'s loop (untouched) with the start state and this table changed; `c8_trainlog`'s two
guards kept. Pushed, with its tests, before any update.

| run | weights at start | Adam's state at start | rate (factor on 1e-3 at update s) | trained | saves |
|---|---|---|---|---|---|
| T288_3 | A0's 256 | B_K's at 256 | 1 at 257–288 | 256 → 288 | 288 (+ ``state288.pt``, the whole state) |
| XA_3 | A0's 256 | T288_3's at 288 | 1.58 at 257–272, then 1 | 256 → 352 | 272, 280–352 |
| XA0_3 | A0's 256 | T288_3's at 288 | 1 | 256 → 352 | 280–352 |
| XB_3 | T288_3's 288 | B_K's at 256 | 1.58 at 289–304, then 1 | 288 → 384 | 304, 312–384 |
| XB0_3 | T288_3's 288 | B_K's at 256 | 1 | 288 → 384 | 312–384 |

    python -m trackC_writeup.c8ps3v_train train --run T288_3      # ≈ 15 GPU-min, first
    python -m trackC_writeup.c8ps3v_train train --run XA_3        # ≈ 43 GPU-min each
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from core import train_guard as tg
from trackA_force.a1a import REPO
from trackC_writeup import c4_train as ct
from trackC_writeup import c8_trainlog as tl
from trackC_writeup import c8p_rules as r8p
from trackC_writeup import c8ph_rules as rh
from trackC_writeup import c8pm_train as mt
from trackC_writeup import c8pn_train as nt

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/s3v")
HDD = Path("/run/media/system/WDS_500/Mets_hdd_storage")
SEED_ORDER = 2                                   # the third order: BK_3's, BKd158_3's, BKLd158_3's
EARLY, LATE = rh.BRANCH_FROM, r8p.LATE_FROM      # 256, 288
SPAN, FACTOR = 16, 1.58
BASE = ("BK_3", "c8p/n2/BK_3")                   # the recipe copied (all but start state and rate)
REPLAY = "T288_3"
RUNS = (REPLAY, "XA_3", "XA0_3", "XB_3", "XB0_3")
#: each run's start step, last update, and the updates at the high rate
START = {REPLAY: EARLY, "XA_3": EARLY, "XA0_3": EARLY, "XB_3": LATE, "XB0_3": LATE}
UNTIL = {REPLAY: LATE, "XA_3": 352, "XA0_3": 352, "XB_3": 384, "XB0_3": 384}
HIGH = {REPLAY: (), "XA_3": tuple(range(EARLY + 1, EARLY + SPAN + 1)), "XA0_3": (),
        "XB_3": tuple(range(LATE + 1, LATE + SPAN + 1)), "XB0_3": ()}
SAVES = {REPLAY: (LATE,),
         "XA_3": (EARLY + SPAN,) + tuple(EARLY + o for o in (24, 32, 48, 64, 80, 96)),
         "XA0_3": tuple(EARLY + o for o in (24, 32, 48, 64, 80, 96)),
         "XB_3": (LATE + SPAN,) + tuple(LATE + o for o in (24, 32, 48, 64, 80, 96)),
         "XB0_3": tuple(LATE + o for o in (24, 32, 48, 64, 80, 96))}
#: whose weights and whose Adam state each run starts from
WEIGHTS = {REPLAY: "A0_256", "XA_3": "A0_256", "XA0_3": "A0_256", "XB_3": "T288", "XB0_3": "T288"}
OPT = {REPLAY: "BK_256", "XA_3": "T288", "XA0_3": "T288", "XB_3": "BK_256", "XB0_3": "BK_256"}
OPT_STEP = {"BK_256": EARLY, "T288": LATE}


class C8ps3vTrainRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps3v_train.py").read_bytes()).hexdigest()[:12]


def codes() -> dict:
    from trackC_writeup import c8_causal as cc8
    return {"c8ps3v_train": code_sha(), "c8_trainlog": tl.code_sha(), "c8pn_train": nt.code_sha(),
            "c8pm_train": mt.code_sha(), "c8ph_rules": rh.code_sha(), "c8p_rules": r8p.code_sha(),
            "c8_causal": cc8.code_sha(), "c4_train": ct.code_sha()}


def rate(run: str, s: int) -> float:
    """The factor on the peak at update s: 1.58 at the run's high-rate updates, else 1."""
    if run not in RUNS:
        raise C8ps3vTrainRefused(f"run {run}")
    if not START[run] < s <= UNTIL[run]:
        raise C8ps3vTrainRefused(f"{run}: update {s} outside {START[run] + 1}–{UNTIL[run]}")
    return FACTOR if s in HIGH[run] else 1.0


def check_recipe(run: str, hdd: Path = HDD) -> dict:
    """BK_3's meta.json names the recipe copied: A0's 256 with B_K's moments, the third order, the peak
    flat, n_micro and compile; the start state and the rate change here."""
    if run not in RUNS:
        raise C8ps3vTrainRefused(f"run {run}")
    base, rel = BASE
    meta = json.loads((hdd / rel / "meta.json").read_text())
    if list(meta.get("init", [])[:2]) != ["A0", EARLY] or meta.get("seed_order") != SEED_ORDER \
            or float(meta.get("factor", -1)) != 1.0 or meta.get("window") is not None:
        raise C8ps3vTrainRefused(f"{base}'s meta.json: init {meta.get('init')}, seed {meta.get('seed_order')}, "
                                 f"factor {meta.get('factor')}, window {meta.get('window')}")
    return {"recipe_of": base, "factor": FACTOR if HIGH[run] else 1.0, "high": list(HIGH[run]),
            "weights": WEIGHTS[run], "opt_state": OPT[run],
            "base_perm_sha256": meta.get("perm_sha256"), "base_n_micro": meta.get("n_micro"),
            "base_compile": meta.get("compile")}


def opt_tensors(sd: dict) -> dict:
    """{(param index, name): tensor} of an optimiser state_dict's m and v."""
    return {(int(i), k): v for i, st in sd["state"].items() for k, v in st.items() if k in ("exp_avg", "exp_avg_sq")}


def check_swap(model, opt, w_src: dict, o_src: dict) -> dict:
    """After the swap: every weight and every m and v tensor equal to its source bit for bit, and the
    step counter the source's. Refuses otherwise."""
    import torch
    sd = model.state_dict()
    if set(sd) != set(w_src):
        raise C8ps3vTrainRefused("weights: other keys than the source's")
    bad_w = [k for k in sd if not torch.equal(sd[k].detach().cpu(), w_src[k].detach().cpu())]
    a, b = opt_tensors(opt.state_dict()), opt_tensors(o_src)
    if set(a) != set(b) or len(a) == 0:
        raise C8ps3vTrainRefused(f"optimiser: {len(a)} m/v tensors against the source's {len(b)}")
    bad_o = [k for k in a if not torch.equal(a[k].detach().cpu(), b[k].detach().cpu())]
    steps = {int(float(v["step"])) for v in opt.state_dict()["state"].values()}
    src_steps = {int(float(v["step"])) for v in o_src["state"].values()}
    if bad_w or bad_o or steps != src_steps:
        raise C8ps3vTrainRefused(f"swap not exact: weights {bad_w[:3]}, m/v {bad_o[:3]}, steps {steps} vs {src_steps}")
    return {"weights_bit_equal": True, "mv_bit_equal": True, "n_mv": len(a), "opt_step": sorted(steps)}


def _start_state(run: str, device, root: Path):
    """The run's model and optimiser before its first update, with the swap checked."""
    from trackC_writeup import c8_causal as cc8
    from trackC_writeup import c4pdf_bk as bk
    import torch
    model, opt, s0 = cc8._init_state("BKup", device, root / run)     # A0's 256 + B_K's moments, step-checked
    if s0 != EARLY:
        raise C8ps3vTrainRefused(f"init at {s0}, not {EARLY}")
    if run == REPLAY:
        return model, opt, {"swap": None}
    st = torch.load(root / REPLAY / "state288.pt", map_location=device, weights_only=False)
    if int(st["step"]) != LATE or st.get("arm") != REPLAY or not (root / REPLAY / "done.json").exists():
        raise C8ps3vTrainRefused(f"{REPLAY}'s state288.pt at {st.get('step')}, arm {st.get('arm')}, or not done")
    w_src = {k: v.clone() for k, v in model.state_dict().items()} if WEIGHTS[run] == "A0_256" else st["model"]
    o_src = st["opt"] if OPT[run] == "T288" else bk._moments(device)
    model.load_state_dict(w_src)
    opt.load_state_dict(o_src)
    chk = check_swap(model, opt, w_src, o_src)
    if chk["opt_step"] != [OPT_STEP[OPT[run]]]:
        raise C8ps3vTrainRefused(f"{run}: optimiser at steps {chk['opt_step']}, not {OPT_STEP[OPT[run]]}")
    return model, opt, {"swap": chk, "replay_code": st.get("code")}


def train(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c8p
    from trackC_writeup import c4pdf_train as pt
    run = a.run
    rec = check_recipe(run)
    root = Path(a.root).resolve()
    s0, upto, sv = START[run], UNTIL[run], SAVES[run]
    d = nt.arm_dir(root, run)
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    tg.refuse_if_marked(d)
    torch, device = ct._torch()
    import transformers
    rows = ct.open_rows(ct.ROOT)
    perm = mt.order(SEED_ORDER)
    hook = mt.check_hook(rows, perm)
    if hook["perm_sha256"] != rec["base_perm_sha256"]:
        raise C8ps3vTrainRefused(f"order {hook['perm_sha256']} is not BK_3's ({rec['base_perm_sha256']})")
    if a.n_micro != rec["base_n_micro"] or a.compile != rec["base_compile"]:
        raise C8ps3vTrainRefused(f"n_micro {a.n_micro}, compile {a.compile}: BK_3 ran "
                                 f"{rec['base_n_micro']}, {rec['base_compile']}")
    print(json.dumps({"hook": "pass", "run": run, **hook}), flush=True)
    model, opt, swap = _start_state(run, device, root)
    cs = codes()
    state, start, losses = d / "resume.pt", s0, []
    if state.exists():
        r0 = torch.load(state, map_location=device, weights_only=False)
        tl.check_resume(r0, run, cs, state)
        model.load_state_dict(r0["model"])
        opt.load_state_dict(r0["opt"])
        start, losses = int(r0["step"]), list(r0["losses"])
    ct._jdump(d / "hook.json", {"code": cs, "seed": SEED_ORDER, **hook})
    if nt.finish_if_done(d, run, losses, s0, start, upto):
        return 0
    meta_p = d / "meta.json"
    if meta_p.exists() and start > s0:
        m0 = json.loads(meta_p.read_text())
        if m0.get("code") != cs or m0["n_micro"] != a.n_micro or m0["compile"] != a.compile \
                or m0["seed_order"] != SEED_ORDER:
            raise C8ps3vTrainRefused(f"{run}: meta.json names code {m0.get('code')}, n_micro {m0['n_micro']}, "
                                     f"compile {m0['compile']}, seed {m0['seed_order']}")
    else:
        ct._jdump(meta_p, {"design": "trackC_writeup/design-C8ps3v.md", "arm": run, "code": cs, **rec, **swap,
                           "rate": f"peak; {FACTOR} x peak at {rec['high']}" if rec["high"] else "peak flat",
                           "seed_order": SEED_ORDER, "perm_sha256": hook["perm_sha256"],
                           "n_micro": a.n_micro, "compile": a.compile, "attn": "sdpa",
                           "amp": "bf16 autocast, float32 master", "tf32": False,
                           "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                           "transformers": transformers.__version__,
                           "init": [WEIGHTS[run], s0, f"Adam's state {OPT[run]}"],
                           "data": f"order 3's iterations {s0}-{upto - 1} (seed {SEED_ORDER})",
                           "from": s0, "until": upto, "saves": list(sv)})
    fwd = torch.compile(model) if a.compile else model
    torn = tl.repair_tail(d / "train_log.jsonl")
    log = (d / "train_log.jsonl").open("a")
    log.write(json.dumps({"segment": {"from": start, "until": upto, "code": cs,  # json-writer: per-update JSONL log
                                      "torn_tail": torn,
                                      "started": time.strftime("%Y-%m-%dT%H:%M:%S")}}) + "\n")
    c8p._drop_orphans(d, start, sv, log)
    if start == s0 and not (d / "ckpt" / f"step{s0}").exists():
        ct.save_ckpt(model, d / "ckpt" / f"step{s0}")
    t0, last, seg0 = time.time(), start, start

    def save_state(s, path=state):
        tmp = path.with_suffix(".tmp")
        torch.save(tl.resume_body(run, cs, model=model.state_dict(), opt=opt.state_dict(), step=s,
                                  losses=losses), tmp)
        tmp.replace(path)
    for s in range(start + 1, upto + 1):
        x = torch.from_numpy(mt.batch_of(rows, perm, s - 1).astype(np.int64)).to(device, non_blocking=True)
        r = ct.step_once(fwd, opt, x, rate(run, s) * ct.PEAK, a.n_micro)
        if not math.isfinite(r["loss"]):
            tg.mark_refused(d, first_bad=s, reason="non-finite loss")
            log.close()
            raise tg.TrainRefused(f"{run} step {s}: loss {r['loss']}")
        r = {"step": s, **r, "wall_s": round(time.time() - t0, 2)}
        log.write(json.dumps(r) + "\n")  # json-writer: per-update JSONL log
        log.flush()
        losses.append(r["loss"])
        if s in sv:
            ct.save_ckpt(model, d / "ckpt" / f"step{s}")
        if run == REPLAY and s == LATE:
            save_state(s, d / "state288.pt")                 # the whole state the swaps load
        if s in sv or s - last >= a.resume_every or s == upto:
            save_state(s)
            last = s
        if s % pt.DIVERGE_EVERY == 0 or s == upto:
            bad = nt.first_bad(losses, s0)
            if bad is not None:
                save_state(s)
                tg.mark_refused(d, first_bad=bad, reason="diverged", detected=s)
                log.close()
                raise tg.TrainRefused(f"{run} diverged from update {bad}: stopped at {s}")
        if s % 10 == 0 or s == upto or s - seg0 <= 2:
            print(json.dumps({"run": run, "step": s, "lr": r["lr"]}), flush=True)   # no loss printed (unread)
    log.close()
    tg.mark_done(d, upto)
    print(json.dumps({"done": run, "until": upto, "wall_s": round(time.time() - t0)}), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="c8ps3v_train")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("train")
    q.add_argument("--run", required=True, choices=RUNS)
    q.add_argument("--root", default=str(ROOT))
    q.add_argument("--n-micro", type=int, default=512)
    q.add_argument("--no-compile", dest="compile", action="store_false")
    q.add_argument("--resume-every", type=int, default=25)
    a = p.parse_args(argv)
    return {"train": train}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
