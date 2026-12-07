"""
trackC_writeup/c8popp_train.py — C8′ (o″)'s one arm (`design-C8popp.md`): **BK_R**, B_K's recipe (A0's 256,
B_K's moments, the peak rate flat, no window) on **BKR's data order** (`c8pm_train.order()`, seed
``c8pm_train.SEED_ORDER``), so BKR, BKM_R, BKX_R and BKL_R get the twin B_K is on B_K↑'s order.

A fork of `c8pn_train.py`'s loop (which is pinned by (n1)'s arms and not edited); its guards are
imported (``first_bad``, ``finish_if_done``, ``arm_dir``): a refused run stays refused
(`core/train_guard.py`), a step is read only through ``check_readable``. Saves every state either the
early (280–352) or the late (312–384) arms hold. Pushed, with its tests, before any BK_R checkpoint.

    python -m trackC_writeup.c8popp_train train          # ≈ 1 GPU-h (128 updates at ≈ 27 s)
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
from trackC_writeup import c8pm_train as mt
from trackC_writeup import c8pn_train as nt

ARM = "BK_R"
ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/opp")
FROM, UNTIL = 256, 384
SAVES = (280, 288, 304, 312, 320, 336, 352, 368, 384)
BK_META = Path("/run/media/system/HDD_1TB/mets_data/c4pdf/BK/meta.json")


class C8poppTrainRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8popp_train.py").read_bytes()).hexdigest()[:12]


def codes() -> dict:
    from trackC_writeup import c8_causal as cc8
    return {"c8popp_train": code_sha(), "c8pn_train": nt.code_sha(), "c8pm_train": mt.code_sha(),
            "c8_causal": cc8.code_sha(), "c4_train": ct.code_sha()}


def rate(s: int) -> float:
    """B_K's: the peak at every update (factor 1)."""
    if not FROM < s <= UNTIL:
        raise C8poppTrainRefused(f"update {s} outside {FROM + 1}–{UNTIL}")
    return 1.0


def check_recipe() -> dict:
    meta = json.loads(BK_META.read_text())
    if meta.get("rate") != "peak flat" or list(meta.get("init", [])[:2]) != ["A0", FROM]:
        raise C8poppTrainRefused(f"B_K's meta.json: rate {meta.get('rate')!r}, init {meta.get('init')}")
    return {"twin": "BK", "factor": 1.0, "window": None, "rate": "peak flat"}


def train(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c8_causal as cc8
    from trackC_writeup import c8p
    from trackC_writeup import c4pdf_train as pt
    rec = check_recipe()
    d = nt.arm_dir(Path(a.root), ARM)
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    tg.refuse_if_marked(d)
    torch, device = ct._torch()
    import transformers
    rows = ct.open_rows(ct.ROOT)
    perm = mt.order()
    hook = mt.check_hook(rows, perm)
    print(json.dumps({"hook": "pass", "arm": ARM, **hook}), flush=True)
    model, opt, s0 = cc8._init_state("BKup", device, d)        # A0's 256 + B_K's moments, step-checked
    if s0 != FROM:
        raise C8poppTrainRefused(f"init at {s0}, not {FROM}")
    cs = codes()
    state, start, losses = d / "resume.pt", s0, []
    if state.exists():
        r0 = torch.load(state, map_location=device, weights_only=False)
        if r0["code"] != cs:
            raise C8poppTrainRefused(f"resume state from code {r0['code']}, now {cs}")
        model.load_state_dict(r0["model"])
        opt.load_state_dict(r0["opt"])
        start, losses = int(r0["step"]), list(r0["losses"])
    ct._jdump(d / "hook.json", {"code": cs, "seed": mt.SEED_ORDER, **hook})
    if nt.finish_if_done(d, ARM, losses, s0, start, UNTIL):
        return 0
    meta_p = d / "meta.json"
    if meta_p.exists() and start > s0:
        m0 = json.loads(meta_p.read_text())
        if m0.get("code") != cs or m0["n_micro"] != a.n_micro or m0["compile"] != a.compile:
            raise C8poppTrainRefused(f"{ARM}: meta.json names code {m0.get('code')}, n_micro "
                                     f"{m0['n_micro']}, compile {m0['compile']}")
    else:
        ct._jdump(meta_p, {"design": "trackC_writeup/design-C8popp.md", "arm": ARM, "code": cs, **rec,
                           "seed_order": mt.SEED_ORDER, "perm_sha256": hook["perm_sha256"],
                           "n_micro": a.n_micro, "compile": a.compile, "attn": "sdpa",
                           "amp": "bf16 autocast, float32 master", "tf32": False,
                           "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                           "transformers": transformers.__version__,
                           "init": ["A0", FROM, "moments as B_K (c4pdf_bk._moments)"],
                           "data": f"B_K↑'s iterations {mt.WINDOW[0]}-{mt.WINDOW[1] - 1}, rows permuted "
                                   f"(seed {mt.SEED_ORDER}, BKR's order)",
                           "until": UNTIL, "saves": list(SAVES)})
    fwd = torch.compile(model) if a.compile else model
    log = (d / "train_log.jsonl").open("a")
    log.write(json.dumps({"segment": {"from": start, "until": UNTIL, "code": cs,  # json-writer: per-update JSONL log
                                      "started": time.strftime("%Y-%m-%dT%H:%M:%S")}}) + "\n")
    c8p._drop_orphans(d, start, SAVES, log)
    if start == s0 and not (d / "ckpt" / f"step{s0}").exists():
        ct.save_ckpt(model, d / "ckpt" / f"step{s0}")
    t0, last, seg0 = time.time(), start, start

    def save_state(s):
        tmp = state.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": s, "code": cs,
                    "losses": losses}, tmp)
        tmp.replace(state)
    for s in range(start + 1, UNTIL + 1):
        x = torch.from_numpy(mt.batch_of(rows, perm, s - 1).astype(np.int64)).to(device, non_blocking=True)
        r = ct.step_once(fwd, opt, x, rate(s) * ct.PEAK, a.n_micro)
        if not math.isfinite(r["loss"]):
            tg.mark_refused(d, first_bad=s, reason="non-finite loss")
            log.close()
            raise tg.TrainRefused(f"{ARM} step {s}: loss {r['loss']}")
        r = {"step": s, **r, "wall_s": round(time.time() - t0, 2)}
        log.write(json.dumps(r) + "\n")  # json-writer: per-update JSONL log
        log.flush()
        losses.append(r["loss"])
        if s in SAVES:
            ct.save_ckpt(model, d / "ckpt" / f"step{s}")
        if s in SAVES or s - last >= a.resume_every or s == UNTIL:
            save_state(s)
            last = s
        if s % pt.DIVERGE_EVERY == 0 or s == UNTIL:
            bad = nt.first_bad(losses, s0)
            if bad is not None:
                save_state(s)
                tg.mark_refused(d, first_bad=bad, reason="diverged", detected=s)
                log.close()
                raise tg.TrainRefused(f"{ARM} diverged from update {bad}: stopped at {s}")
        if s % 10 == 0 or s == UNTIL or s - seg0 <= 2:
            print(json.dumps({"arm": ARM, "step": s, "lr": r["lr"]}), flush=True)   # no loss printed (unread)
    log.close()
    tg.mark_done(d, UNTIL)
    print(json.dumps({"done": ARM, "until": UNTIL, "wall_s": round(time.time() - t0)}), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="c8popp_train")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("train")
    q.add_argument("--root", default=str(ROOT))
    q.add_argument("--n-micro", type=int, default=512)
    q.add_argument("--no-compile", dest="compile", action="store_false")
    q.add_argument("--resume-every", type=int, default=25)
    a = p.parse_args(argv)
    return {"train": train}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
