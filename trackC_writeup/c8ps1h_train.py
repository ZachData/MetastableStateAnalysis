"""
trackC_writeup/c8ps1h_train.py — C8′ (s1′h)'s arms (`design-C8ps1h.md`): the 1.58 dose at early timing
on order R (``c8pm_train.order(1)``) over windows of 5, 6 or 7 updates, the window curve between
(s1′g)'s 4 (S 0.18) and (s1′f)'s 8 (S 2.41). A copy of `c8ps1g_train.py` (untouched) with this table,
root and strings changed and nothing else. Pushed, with its tests, before any of its arms' first update.

| arm | rate (factor on 1e-3 at update s) | trained to | saves | runs |
|---|---|---|---|---|
| BKd158w6_R | 1.58 over 257–262, then 1 | 352 | 256, 272, 280–352 | first |
| BKd158w5_R | 1.58 over 257–261 | 352 | as above | if S(6) > 1.594 |
| BKd158w7_R | 1.58 over 257–263 | 352 | as above | if S(6) < 0.797 |
| BKd158w6b_R | as BKd158w6_R (a re-run, added after w5, w6 had run) | 352 | as above | added 2026-12-09 |

    python -m trackC_writeup.c8ps1h_train train --arm BKd158w6_R      # ≈ 36 GPU-min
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

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/s1h")
HDD = Path("/run/media/system/WDS_500/Mets_hdd_storage")
SEED_ORDER = 1                                   # BKR's order (order R), BKM_R's and BK_R's
FROM = rh.BRANCH_FROM                            # 256
EARLY6 = tuple(FROM + o for o in (24, 32, 48, 64, 80, 96))   # 280 .. 352, as c8pn2_train.EARLY6
#: the arm whose recipe each copies (all but the factor), its directory, and the arm's factor
BASE = ("BKM_R", "c8p/n1/BKM_R", 1.4227)
BASE_SPAN = 16
#: each arm's factor and window length (updates 257 .. 256 + span); a second arm is added here, with a
#: span set by the design's interpolation, only if the first arm's S misses the gate
FACTOR = {"BKd158w5_R": 1.58, "BKd158w6_R": 1.58, "BKd158w7_R": 1.58, "BKd158w6b_R": 1.58}
SPAN = {"BKd158w5_R": 5, "BKd158w6_R": 6, "BKd158w7_R": 7,
        "BKd158w6b_R": 6}   # a same-recipe re-run of w6 (/challenge-pr on #476 round 2, finding 2)
ARMS = tuple(FACTOR)
SAVES = {a: (rh.UP_AT,) + EARLY6 for a in ARMS}


class C8ps1hTrainRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps1h_train.py").read_bytes()).hexdigest()[:12]


def codes() -> dict:
    from trackC_writeup import c8_causal as cc8
    return {"c8ps1h_train": code_sha(), "c8pn_train": nt.code_sha(), "c8pm_train": mt.code_sha(),
            "c8ph_rules": rh.code_sha(), "c8p_rules": r8p.code_sha(), "c8_causal": cc8.code_sha(),
            "c4_train": ct.code_sha()}


def order_r() -> np.ndarray:
    return mt.order(SEED_ORDER)


def until(arm: str) -> int:
    return max(SAVES[arm])


def rate(arm: str, s: int) -> float:
    """The factor on the peak at update s: the arm's factor over 257 .. 256 + its span, else 1."""
    if arm not in FACTOR:
        raise C8ps1hTrainRefused(f"arm {arm}")
    if not FROM < s <= until(arm):
        raise C8ps1hTrainRefused(f"{arm}: update {s} outside {FROM + 1}–{until(arm)}")
    return FACTOR[arm] if FROM < s <= FROM + SPAN[arm] else 1.0


def check_recipe(arm: str, hdd: Path = HDD) -> dict:
    """BKM_R's meta.json names the recipe copied: A0's 256, order R, BKM_R's factor over 257–272, the
    same saves and end; the factor and the window's end change here."""
    if arm not in FACTOR:
        raise C8ps1hTrainRefused(f"arm {arm}")
    base, rel, c0 = BASE
    meta = json.loads((hdd / rel / "meta.json").read_text())
    if list(meta.get("init", [])[:2]) != ["A0", FROM] or meta.get("seed_order") != SEED_ORDER \
            or float(meta.get("factor", -1)) != c0 or meta.get("window") != [FROM + 1, FROM + BASE_SPAN] \
            or meta.get("until") != until(arm) or tuple(meta.get("saves", ())) != SAVES[arm]:
        raise C8ps1hTrainRefused(f"{base}'s meta.json: init {meta.get('init')}, seed {meta.get('seed_order')}, "
                               f"factor {meta.get('factor')}, window {meta.get('window')}, until "
                               f"{meta.get('until')}, saves {meta.get('saves')}")
    return {"recipe_of": base, "factor": FACTOR[arm], "window": [FROM + 1, FROM + SPAN[arm]],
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
    perm = order_r()
    hook = mt.check_hook(rows, perm)
    if hook["perm_sha256"] != rec["base_perm_sha256"]:
        raise C8ps1hTrainRefused(f"order {hook['perm_sha256']} is not BKM_R's ({rec['base_perm_sha256']})")
    if a.n_micro != rec["base_n_micro"] or a.compile != rec["base_compile"]:
        raise C8ps1hTrainRefused(f"n_micro {a.n_micro}, compile {a.compile}: BKM_R ran "
                               f"{rec['base_n_micro']}, {rec['base_compile']}")
    print(json.dumps({"hook": "pass", "arm": arm, **hook}), flush=True)
    model, opt, s0 = cc8._init_state("BKup", device, d)        # A0's 256 + B_K's moments, step-checked
    if s0 != FROM:
        raise C8ps1hTrainRefused(f"init at {s0}, not {FROM}")
    cs = codes()
    state, start, losses = d / "resume.pt", s0, []
    if state.exists():
        r0 = torch.load(state, map_location=device, weights_only=False)
        if r0["code"] != cs:
            raise C8ps1hTrainRefused(f"resume state from code {r0['code']}, now {cs}")
        model.load_state_dict(r0["model"])
        opt.load_state_dict(r0["opt"])
        start, losses = int(r0["step"]), list(r0["losses"])
    ct._jdump(d / "hook.json", {"code": cs, "seed": SEED_ORDER, **hook})
    if nt.finish_if_done(d, arm, losses, s0, start, upto):
        return 0
    meta_p = d / "meta.json"
    if meta_p.exists() and start > s0:
        m0 = json.loads(meta_p.read_text())
        if m0.get("code") != cs or m0["n_micro"] != a.n_micro or m0["compile"] != a.compile \
                or m0["seed_order"] != SEED_ORDER:
            raise C8ps1hTrainRefused(f"{arm}: meta.json names code {m0.get('code')}, n_micro {m0['n_micro']}, "
                                    f"compile {m0['compile']}, seed {m0['seed_order']}")
    else:
        ct._jdump(meta_p, {"design": "trackC_writeup/design-C8ps1h.md", "arm": arm, "code": cs, **rec,
                           "rate": f"peak; {rec['factor']} x peak for {rec['window'][0]}-{rec['window'][1]}",
                           "seed_order": SEED_ORDER, "perm_sha256": hook["perm_sha256"],
                           "n_micro": a.n_micro, "compile": a.compile, "attn": "sdpa",
                           "amp": "bf16 autocast, float32 master", "tf32": False,
                           "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                           "transformers": transformers.__version__,
                           "init": ["A0", FROM, "moments as B_K (c4pdf_bk._moments)"],
                           "data": f"B_K↑'s iterations {mt.WINDOW[0]}-{mt.WINDOW[1] - 1}, rows permuted "
                                   f"(seed {SEED_ORDER}, BKR's order)",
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
    p = argparse.ArgumentParser(prog="c8ps1h_train")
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
