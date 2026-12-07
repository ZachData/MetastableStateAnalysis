"""
trackC_writeup/c8pppp_train.py — C8′ (p″)'s two late dose arms (`design-C8pppp.md`): the overshoot's
size at **late** timing (289–304), on the **third data order** (``c8pn2_train.order3()``, seed 2),
whose twin BK_3 and late arm BKL_3 (1.5054) already exist with records, and whose early arm at 1.58
(BKd158_3, (p)) reads S 5.00 per item. Each new arm copies BKL_3's recipe (its ``meta.json`` checked in
``check_recipe``: A0's 256, the third order, window 289–304, saves, end 384) and changes only the factor.

| arm | rate (factor on 1e-3 at update s) | trained to | saves |
|---|---|---|---|
| BKLd158_3 | 1.58 over 289–304, else 1 (early's top dose in (p)) | 384 | 288, 304, 312–384 |
| BKLd170_3 | 1.70 over 289–304, else 1 (beyond any dose read) | 384 | 288, 304, 312–384 |

A copy of `c8pp_train.py`'s loop (pinned by (p)'s records, not edited) with the window moved; the
guards are `c8pn_train`'s (``first_bad``, ``finish_if_done``, ``arm_dir``): a refused run stays
refused (`core/train_guard.py`). Pushed, with its tests, before any (p″) checkpoint.

    python -m trackC_writeup.c8pppp_train train --arm BKLd158_3     # ≈ 57 GPU-min (128 updates at ≈ 27 s)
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
from trackC_writeup import c8p_rules as r8p
from trackC_writeup import c8ph_rules as rh
from trackC_writeup import c8pm_train as mt
from trackC_writeup import c8pn_train as nt
from trackC_writeup import c8pn2_train as t3

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/pp")
HDD = Path("/run/media/system/WDS_500/Mets_hdd_storage")
SEED_ORDER3 = t3.SEED_ORDER3                     # 2, the third order
FROM = rh.BRANCH_FROM                            # 256, where every arm starts
LATE_FROM = r8p.LATE_FROM                        # 288; the window is 289–304
#: the arm whose recipe each copies (all but the factor), its directory, and its factor
BASE = ("BKL_3", "c8p/n2/BKL_3", r8p.C_LATE)
FACTOR = {"BKLd158_3": 1.58, "BKLd170_3": 1.70}
ARMS = tuple(FACTOR)
SPAN = r8p.LATE_SPAN                             # 16
SAVES = {a: t3.SAVES["BKL_3"] for a in ARMS}     # 288, 304, 312 .. 384


class C8ppppTrainRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pppp_train.py").read_bytes()).hexdigest()[:12]


def codes() -> dict:
    from trackC_writeup import c8_causal as cc8
    return {"c8pppp_train": code_sha(), "c8pn2_train": t3.code_sha(), "c8pn_train": nt.code_sha(),
            "c8pm_train": mt.code_sha(), "c8ph_rules": rh.code_sha(), "c8p_rules": r8p.code_sha(),
            "c8_causal": cc8.code_sha(), "c4_train": ct.code_sha()}


def order3() -> np.ndarray:
    return mt.order(SEED_ORDER3)


def until(arm: str) -> int:
    return max(SAVES[arm])


def rate(arm: str, s: int) -> float:
    """The factor on the peak at update s: the arm's factor over 289–304, else 1."""
    if arm not in FACTOR:
        raise C8ppppTrainRefused(f"arm {arm}")
    if not FROM < s <= until(arm):
        raise C8ppppTrainRefused(f"{arm}: update {s} outside {FROM + 1}–{until(arm)}")
    return FACTOR[arm] if LATE_FROM < s <= LATE_FROM + SPAN else 1.0


def check_recipe(arm: str, hdd: Path = HDD) -> dict:
    """BKL_3's meta.json names the recipe copied: A0's 256, the third order, BKL_3's factor over
    289–304, the same saves and end; only the factor changes here."""
    if arm not in FACTOR:
        raise C8ppppTrainRefused(f"arm {arm}")
    base, rel, c0 = BASE
    meta = json.loads((hdd / rel / "meta.json").read_text())
    if list(meta.get("init", [])[:2]) != ["A0", FROM] or meta.get("seed_order") != SEED_ORDER3 \
            or float(meta.get("factor", -1)) != c0 or meta.get("window") != [LATE_FROM + 1, LATE_FROM + SPAN] \
            or meta.get("until") != until(arm) or tuple(meta.get("saves", ())) != SAVES[arm]:
        raise C8ppppTrainRefused(f"{base}'s meta.json: init {meta.get('init')}, seed {meta.get('seed_order')}, "
                                 f"factor {meta.get('factor')}, window {meta.get('window')}, until "
                                 f"{meta.get('until')}, saves {meta.get('saves')}")
    return {"recipe_of": base, "factor": FACTOR[arm], "window": [LATE_FROM + 1, LATE_FROM + SPAN],
            "base_perm_sha256": meta.get("perm_sha256"), "base_n_micro": meta.get("n_micro"),
            "base_compile": meta.get("compile")}


def train(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c8_causal as cc8
    from trackC_writeup import c8p
    from trackC_writeup import c4pdf_train as pt
    arm = a.arm
    rec = check_recipe(arm)
    upto, sv = until(arm), SAVES[arm]
    d = nt.arm_dir(Path(a.root), arm)
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    tg.refuse_if_marked(d)
    torch, device = ct._torch()
    import transformers
    rows = ct.open_rows(ct.ROOT)
    perm = order3()
    hook = mt.check_hook(rows, perm)
    if hook["perm_sha256"] != rec["base_perm_sha256"]:
        raise C8ppppTrainRefused(f"order {hook['perm_sha256']} is not BKL_3's ({rec['base_perm_sha256']})")
    if a.n_micro != rec["base_n_micro"] or a.compile != rec["base_compile"]:
        raise C8ppppTrainRefused(f"n_micro {a.n_micro}, compile {a.compile}: BKL_3 ran "
                                 f"{rec['base_n_micro']}, {rec['base_compile']}")
    print(json.dumps({"hook": "pass", "arm": arm, **hook}), flush=True)
    model, opt, s0 = cc8._init_state("BKup", device, d)        # A0's 256 + B_K's moments, step-checked
    if s0 != FROM:
        raise C8ppppTrainRefused(f"init at {s0}, not {FROM}")
    cs = codes()
    state, start, losses = d / "resume.pt", s0, []
    if state.exists():
        r0 = torch.load(state, map_location=device, weights_only=False)
        if r0["code"] != cs:
            raise C8ppppTrainRefused(f"resume state from code {r0['code']}, now {cs}")
        model.load_state_dict(r0["model"])
        opt.load_state_dict(r0["opt"])
        start, losses = int(r0["step"]), list(r0["losses"])
    ct._jdump(d / "hook.json", {"code": cs, "seed": SEED_ORDER3, **hook})
    if nt.finish_if_done(d, arm, losses, s0, start, upto):
        return 0
    meta_p = d / "meta.json"
    if meta_p.exists() and start > s0:
        m0 = json.loads(meta_p.read_text())
        if m0.get("code") != cs or m0["n_micro"] != a.n_micro or m0["compile"] != a.compile \
                or m0["seed_order"] != SEED_ORDER3:
            raise C8ppppTrainRefused(f"{arm}: meta.json names code {m0.get('code')}, n_micro {m0['n_micro']}, "
                                     f"compile {m0['compile']}, seed {m0['seed_order']}")
    else:
        ct._jdump(meta_p, {"design": "trackC_writeup/design-C8pppp.md", "arm": arm, "code": cs, **rec,
                           "rate": f"peak; {rec['factor']} x peak for {rec['window'][0]}-{rec['window'][1]}",
                           "seed_order": SEED_ORDER3, "perm_sha256": hook["perm_sha256"],
                           "n_micro": a.n_micro, "compile": a.compile, "attn": "sdpa",
                           "amp": "bf16 autocast, float32 master", "tf32": False,
                           "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                           "transformers": transformers.__version__,
                           "init": ["A0", FROM, "moments as B_K (c4pdf_bk._moments)"],
                           "data": f"B_K↑'s iterations {mt.WINDOW[0]}-{mt.WINDOW[1] - 1}, rows permuted "
                                   f"(seed {SEED_ORDER3}, the third order)",
                           "until": upto, "saves": list(sv)})
    fwd = torch.compile(model) if a.compile else model
    log = (d / "train_log.jsonl").open("a")
    log.write(json.dumps({"segment": {"from": start, "until": upto, "code": cs,  # json-writer: per-update JSONL log
                                      "started": time.strftime("%Y-%m-%dT%H:%M:%S")}}) + "\n")
    c8p._drop_orphans(d, start, sv, log)
    if start == s0 and not (d / "ckpt" / f"step{s0}").exists():
        ct.save_ckpt(model, d / "ckpt" / f"step{s0}")
    t0, last, seg0 = time.time(), start, start

    def save_state(s):
        tmp = state.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": s, "code": cs,
                    "losses": losses}, tmp)
        tmp.replace(state)
    for s in range(start + 1, upto + 1):
        x = torch.from_numpy(mt.batch_of(rows, perm, s - 1).astype(np.int64)).to(device, non_blocking=True)
        r = ct.step_once(fwd, opt, x, rate(arm, s) * ct.PEAK, a.n_micro)
        if not math.isfinite(r["loss"]):
            tg.mark_refused(d, first_bad=s, reason="non-finite loss")
            log.close()
            raise tg.TrainRefused(f"{arm} step {s}: loss {r['loss']}")
        r = {"step": s, **r, "wall_s": round(time.time() - t0, 2)}
        log.write(json.dumps(r) + "\n")  # json-writer: per-update JSONL log
        log.flush()
        losses.append(r["loss"])
        if s in sv:
            ct.save_ckpt(model, d / "ckpt" / f"step{s}")
        if s in sv or s - last >= a.resume_every or s == upto:
            save_state(s)
            last = s
        if s % pt.DIVERGE_EVERY == 0 or s == upto:
            bad = nt.first_bad(losses, s0)
            if bad is not None:
                save_state(s)
                tg.mark_refused(d, first_bad=bad, reason="diverged", detected=s)
                log.close()
                raise tg.TrainRefused(f"{arm} diverged from update {bad}: stopped at {s}")
        if s % 10 == 0 or s == upto or s - seg0 <= 2:
            print(json.dumps({"arm": arm, "step": s, "lr": r["lr"]}), flush=True)   # no loss printed (unread)
    log.close()
    tg.mark_done(d, upto)
    print(json.dumps({"done": arm, "until": upto, "wall_s": round(time.time() - t0)}), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="c8pppp_train")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("train")
    q.add_argument("--arm", required=True, choices=ARMS)
    q.add_argument("--root", default=str(ROOT))
    q.add_argument("--n-micro", type=int, default=512)
    q.add_argument("--no-compile", dest="compile", action="store_false")
    q.add_argument("--resume-every", type=int, default=25)
    a = p.parse_args(argv)
    return {"train": train}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
