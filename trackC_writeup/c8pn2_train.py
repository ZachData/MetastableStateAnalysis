"""
trackC_writeup/c8pn2_train.py — C8′ (n2)'s four arms (`design-C8pn2.md`): a **third data order**
(``c8pm_train.order(SEED_ORDER3)``, seed 2) with its own no-overshoot twin. Each arm copies the recipe
of its BKR-order counterpart (its ``meta.json`` checked in ``check_recipe``) and changes only the order.

| arm | recipe of | rate (factor on 1e-3 at update s) | trained to | saves |
|---|---|---|---|---|
| BK_3 | BK_R (`c8popp_train`) | 1 (the peak, flat) | 384 | 280, 288, 304, 312, 320, 336, 352, 368, 384 |
| BKup_3 | BKR (`c8pm_train`) | 1.5054 over 257–272, then 1 | 352 | 272, 280–352 |
| BKM_3 | BKM_R (`c8pn_train`) | 1.4227 over 257–272, then 1 | 352 | 272, 280–352 |
| BKL_3 | BKL_R (`c8pn_train`) | 1.5054 over 289–304, else 1 | 384 | 288, 304, 312–384 |

A fork of `c8popp_train.py`'s loop (pinned by BK_R's records, not edited); the guards are
`c8pn_train`'s (``first_bad``, ``finish_if_done``, ``arm_dir``): a refused run stays refused
(`core/train_guard.py`). Pushed, with its tests, before any (n2) checkpoint.

    python -m trackC_writeup.c8pn2_train train --arm BK_3      # ≈ 57 GPU-min (128 updates at ≈ 27 s)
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

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/n2")
HDD = Path("/run/media/system/WDS_500/Mets_hdd_storage")
SEED_ORDER3 = 2                                  # placed: the next seed after BKR's 1
FROM = rh.BRANCH_FROM                            # 256
EARLY6 = tuple(FROM + o for o in (24, 32, 48, 64, 80, 96))           # 280 .. 352
LATE6 = tuple(r8p.LATE_FROM + o for o in (24, 32, 48, 64, 80, 96))   # 312 .. 384
#: arm → (the BKR-order arm whose recipe it copies, that arm's directory, factor, window start)
RECIPE = {"BK_3": ("BK_R", "c8p/opp/BK_R", 1.0, None),
          "BKup_3": ("BKR", "c8p/m/BKR", rh.C_UP, FROM),
          "BKM_3": ("BKM_R", "c8p/n1/BKM_R", 1.4227, FROM),
          "BKL_3": ("BKL_R", "c8p/n1/BKL_R", r8p.C_LATE, r8p.LATE_FROM)}
ARMS = tuple(RECIPE)
SPAN = 16
SAVES = {"BK_3": tuple(sorted(set(EARLY6) | set(LATE6))),
         "BKup_3": (rh.UP_AT,) + EARLY6, "BKM_3": (rh.UP_AT,) + EARLY6,
         "BKL_3": (r8p.LATE_FROM, r8p.LATE_TO) + LATE6}


class C8pn2TrainRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pn2_train.py").read_bytes()).hexdigest()[:12]


def codes() -> dict:
    from trackC_writeup import c8_causal as cc8
    return {"c8pn2_train": code_sha(), "c8pn_train": nt.code_sha(), "c8pm_train": mt.code_sha(),
            "c8ph_rules": rh.code_sha(), "c8p_rules": r8p.code_sha(), "c8_causal": cc8.code_sha(),
            "c4_train": ct.code_sha()}


def order3() -> np.ndarray:
    return mt.order(SEED_ORDER3)


def until(arm: str) -> int:
    return max(SAVES[arm])


def rate(arm: str, s: int) -> float:
    """The factor on the peak at update s: ``c`` inside the arm's 16-update window, else 1."""
    if arm not in RECIPE:
        raise C8pn2TrainRefused(f"arm {arm}")
    if not FROM < s <= until(arm):
        raise C8pn2TrainRefused(f"{arm}: update {s} outside {FROM + 1}–{until(arm)}")
    _, _, c, w = RECIPE[arm]
    return c if w is not None and w < s <= w + SPAN else 1.0


def check_recipe(arm: str, hdd: Path = HDD) -> dict:
    """The counterpart's meta.json names this recipe: its factor (or flat rate), A0's 256, BKR's order."""
    twin, rel, c, w = RECIPE[arm]
    meta = json.loads((hdd / rel / "meta.json").read_text())
    if list(meta.get("init", [])[:2]) != ["A0", FROM] or meta.get("seed_order") != mt.SEED_ORDER:
        raise C8pn2TrainRefused(f"{twin}'s meta.json: init {meta.get('init')}, seed {meta.get('seed_order')}")
    if w is None:
        ok = meta.get("rate") == "peak flat"
    else:                              # BKR's meta.json has no `window` (its `rate` string names 257-272)
        ok = float(meta.get("factor", -1)) == c and meta.get("window", [w + 1, w + SPAN]) == [w + 1, w + SPAN]
    if not ok:
        raise C8pn2TrainRefused(f"{twin}'s meta.json: rate {meta.get('rate')!r}, factor {meta.get('factor')}; "
                                f"this arm trains at {c} from {w}")
    return {"recipe_of": twin, "factor": c, "window": None if w is None else [w + 1, w + SPAN],
            "recipe_perm_sha256": meta.get("perm_sha256")}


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
    if hook["perm_sha256"] == rec["recipe_perm_sha256"]:
        raise C8pn2TrainRefused(f"order {SEED_ORDER3} is BKR's order ({hook['perm_sha256']})")
    print(json.dumps({"hook": "pass", "arm": arm, **hook}), flush=True)
    model, opt, s0 = cc8._init_state("BKup", device, d)        # A0's 256 + B_K's moments, step-checked
    if s0 != FROM:
        raise C8pn2TrainRefused(f"init at {s0}, not {FROM}")
    cs = codes()
    state, start, losses = d / "resume.pt", s0, []
    if state.exists():
        r0 = torch.load(state, map_location=device, weights_only=False)
        if r0["code"] != cs:
            raise C8pn2TrainRefused(f"resume state from code {r0['code']}, now {cs}")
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
            raise C8pn2TrainRefused(f"{arm}: meta.json names code {m0.get('code')}, n_micro {m0['n_micro']}, "
                                    f"compile {m0['compile']}, seed {m0['seed_order']}")
    else:
        ct._jdump(meta_p, {"design": "trackC_writeup/design-C8pn2.md", "arm": arm, "code": cs, **rec,
                           "rate": "peak flat" if rec["window"] is None
                           else f"peak; {rec['factor']} x peak for {rec['window'][0]}-{rec['window'][1]}",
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
    p = argparse.ArgumentParser(prog="c8pn2_train")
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
