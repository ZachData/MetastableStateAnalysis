"""
trackC_writeup/c8pn_train.py — C8′ (n1)'s three arms (`design-C8pn.md`): BKM, BKX and BKL's recipes
from A0's 256 on **BKR's data order** (`c8pm_train.order()`, seed ``c8pm_train.SEED_ORDER``), as
BKM_R, BKX_R, BKL_R. A fork of `c8pm_train.py` (which is wired to BKR's one recipe and whose code hash
BKR's records carry, so it is not edited). Pushed, with its tests, before any (n1) checkpoint.

| arm | twin | rate (factor on 1e-3 at update s) | trained to | saves |
|---|---|---|---|---|
| BKM_R | BKM (`c8ph`) | 1.4227 over 257–272, then 1 (``c8ph_rules.rate_factor``) | 352 | 272, 280–352 |
| BKX_R | BKX (`c8pj`) | 1.3962 over 257–272, then 1 (``c8pj_rules.rate_factor``) | 352 | 272, 280–352 |
| BKL_R | BKL (`c8p`) | 1.5054 over 289–304, else 1 (``c8p_rules.late_rate_factor``) | 384 | 288, 304, 312–384 |

The factors are the twins' recorded ones (their ``meta.json``), checked in ``check_recipe`` against
the rule modules. The hook is `c8pm_train`'s (``order``, ``batch_of``, ``check_hook``): the same
permutation as BKR's, so BKR and the three arms share one order.

**A refused run stays refused** (`core/train_guard.py`, its first user): ``refuse_if_marked`` before
any resume, ``mark_refused`` (first bad update) on a non-finite loss or divergence, ``mark_done``
after a clean segment; ``hcheck`` and `c8pn records` read a step only through ``check_readable``.
The divergence detector's loss window is kept in ``resume.pt`` (#418, finding 3), so it spans resumes.

    python -m trackC_writeup.c8pn_train train --arm BKM_R       # ≈ 45 GPU-min (BKR: 27 s/update)
    python -m trackC_writeup.c8pn_train hcheck --out <data>/trackC/c8p/<date>-n1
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
from trackC_writeup import c8pj_rules as rj
from trackC_writeup import c8pm_train as mt
from trackC_writeup import c8pn_rules as rn

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/n1")
#: the twins' factors as their meta.json records them (BKM_c1.4227, BKX_c1.3962; BKL r8p.C_LATE)
FACTOR = {"BKM_R": 1.4227, "BKX_R": 1.3962, "BKL_R": r8p.C_LATE}
TWIN_DIR = {"BKM": "c8p/h/BKM_c1.4227", "BKX": "c8p/j/BKX_c1.3962", "BKL": "c8p/u1f/BKL"}
HDD = Path("/run/media/system/WDS_500/Mets_hdd_storage")
#: beside (hcheck): the step whose drift from A0's 256 is compared with the twin's
DRIFT_AT = {"BKM_R": rh.UP_AT, "BKX_R": rh.UP_AT, "BKL_R": r8p.LATE_TO}


class C8pnTrainRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pn_train.py").read_bytes()).hexdigest()[:12]


def codes() -> dict:
    from trackC_writeup import c8_causal as cc8
    return {"c8pn_train": code_sha(), "c8pn_rules": rn.code_sha(), "c8pm_train": mt.code_sha(),
            "c8ph_rules": rh.code_sha(), "c8pj_rules": rj.code_sha(), "c8p_rules": r8p.code_sha(),
            "c8_causal": cc8.code_sha(), "c4_train": ct.code_sha()}


def rate(arm: str, s: int) -> float:
    if arm == "BKM_R" or arm == "BKX_R":
        return (rh if arm == "BKM_R" else rj).rate_factor(s, FACTOR[arm])
    if arm == "BKL_R":
        return r8p.late_rate_factor(s)
    raise C8pnTrainRefused(f"arm {arm}")


def until(arm: str) -> int:
    return max(rn.states(arm))


def saves(arm: str) -> tuple:
    extra = (rh.UP_AT,) if arm != "BKL_R" else (rn.pk.BASE["BKL"], r8p.LATE_TO)
    return tuple(sorted(set(extra) | set(rn.states(arm))))


def check_recipe(arm: str) -> dict:
    """The factor and schedule are the twin's, read from its meta.json: `factor` (M, X) or `rate` (L).

    BKL's meta.json has no `factor`; its `rate` string names factor and window. (Until #426's
    `/challenge-pr`, finding 4, BKL_R compared r8p.C_LATE with FACTOR, itself; BKL_R trained at 1.5054
    over 289–304 all the same, as its meta.json shows.)"""
    twin = rn.TWIN[arm]
    meta = json.loads((HDD / TWIN_DIR[twin] / "meta.json").read_text())
    if arm == "BKL_R":
        want = f"peak; {FACTOR[arm]} x peak for {r8p.LATE_FROM + 1}-{r8p.LATE_TO}"
        if meta.get("rate") != want:
            raise C8pnTrainRefused(f"{twin}'s meta.json rate is {meta.get('rate')!r}, not {want!r}")
        return {"twin": twin, "factor": FACTOR[arm], "window": [r8p.LATE_FROM + 1, r8p.LATE_TO]}
    if float(meta["factor"]) != FACTOR[arm]:
        raise C8pnTrainRefused(f"{twin} trained at {meta['factor']}, not {FACTOR[arm]}")
    return {"twin": twin, "factor": FACTOR[arm], "window": [rh.BRANCH_FROM + 1, rh.UP_AT]}


def arm_dir(root: Path, arm: str) -> Path:
    return Path(root).resolve() / arm


def ckpt(root: Path, arm: str, s: int) -> Path:
    return arm_dir(root, arm) / "ckpt" / f"step{s}"


def first_bad(losses, s0: int) -> Optional[int]:
    """The divergence detector over the kept loss window (losses from update s0 + 1 on): the first
    update of the diverged run, or None."""
    dv = ct.diverged(losses)
    return None if dv is None else s0 + 1 + dv - (ct.DIVERGE[1] - 1)    # diverged() gives the run's last index


def finish_if_done(d: Path, arm: str, losses, s0: int, start: int, upto: int) -> bool:
    """A resume already at or past the last step: run the divergence check on the kept window, then
    mark done (C8′'s harness list, CodeRabbit on #426). True if there is nothing to train."""
    if upto > start:
        return False
    bad = first_bad(losses, s0)
    if bad is not None:
        tg.mark_refused(d, first_bad=bad, reason="diverged (found on a resume past the last step)",
                        detected=start)
        raise tg.TrainRefused(f"{arm} diverged from update {bad}: found on resume at {start}")
    print(json.dumps({"arm": arm, "resume_step": start, "nothing_to_train": True}))
    tg.mark_done(d, start)
    return True


def train(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c8_causal as cc8
    from trackC_writeup import c8p
    from trackC_writeup import c4pdf_train as pt
    arm = a.arm
    rec = check_recipe(arm)
    upto, sv = until(arm), saves(arm)
    d = arm_dir(Path(a.root), arm)
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    tg.refuse_if_marked(d)
    torch, device = ct._torch()
    import transformers
    rows = ct.open_rows(ct.ROOT)
    perm = mt.order()
    hook = mt.check_hook(rows, perm)
    print(json.dumps({"hook": "pass", "arm": arm, **hook}), flush=True)
    model, opt, s0 = cc8._init_state("BKup", device, d)        # A0's 256 + rebuilt moments, step-checked
    cs = codes()
    state, start, losses = d / "resume.pt", s0, []
    if state.exists():
        r0 = torch.load(state, map_location=device, weights_only=False)
        if r0["code"] != cs:
            raise C8pnTrainRefused(f"resume state from code {r0['code']}, now {cs}")
        model.load_state_dict(r0["model"])
        opt.load_state_dict(r0["opt"])
        start, losses = int(r0["step"]), list(r0["losses"])
    # hook.json only once the resume is accepted: a refused resume leaves the run's provenance as it
    # was (CodeRabbit on #427)
    ct._jdump(d / "hook.json", {"code": cs, "seed": mt.SEED_ORDER, **hook})
    if finish_if_done(d, arm, losses, s0, start, upto):
        return 0
    meta_p = d / "meta.json"
    if meta_p.exists() and start > s0:
        # a resume: resume.pt's code is cs (checked above), and meta.json must name the same code
        # (CodeRabbit on #433); a restart from s0 rewrites meta.json below, under the code that trains
        m0 = json.loads(meta_p.read_text())
        if m0.get("code") != cs:
            raise C8pnTrainRefused(f"{arm}: meta.json names code {m0.get('code')}, resume state {cs}")
        if m0["n_micro"] != a.n_micro or m0["compile"] != a.compile or m0["seed_order"] != mt.SEED_ORDER:
            raise C8pnTrainRefused(f"{arm} began with n_micro {m0['n_micro']}, compile {m0['compile']}, "
                                   f"seed {m0['seed_order']}")
    else:
        ct._jdump(meta_p, {"design": "trackC_writeup/design-C8pn.md", "arm": arm, "code": cs, **rec,
                           "seed_order": mt.SEED_ORDER, "perm_sha256": hook["perm_sha256"],
                           "n_micro": a.n_micro, "compile": a.compile, "attn": "sdpa",
                           "amp": "bf16 autocast, float32 master", "tf32": False,
                           "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                           "transformers": transformers.__version__,
                           "init": ["A0", rh.BRANCH_FROM, "moments as B_K (c4pdf_bk._moments)"],
                           "data": f"B_K↑'s iterations {mt.WINDOW[0]}-{mt.WINDOW[1] - 1}, rows permuted "
                                   f"(seed {mt.SEED_ORDER}, BKR's order)",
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
            bad = first_bad(losses, s0)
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


def hcheck(a) -> int:
    """Beside, not a gate: each arm's drift from A0's 256 at DRIFT_AT, next to its twin's."""
    from core.records import write_record
    from trackC_writeup import c8_causal as cc8
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for arm in rn.ARMS_NEW:
        s = DRIFT_AT[arm]
        tg.check_readable(arm_dir(Path(a.root), arm), s)
        mine = cc8.drift(ckpt(Path(a.root), arm, s), cc8._a0_256())
        twin = cc8.drift(HDD / TWIN_DIR[rn.TWIN[arm]] / "ckpt" / f"step{s}", cc8._a0_256())
        rows[arm] = {"step": s, "drift": mine, "twin_drift": twin, "rel_diff": (mine - twin) / twin}
    write_record(out / "hcheck_n1.json", {"code": codes(), "arms": rows},
                 require_each=(("arms",),))
    print(json.dumps(rows))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="c8pn_train")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("train")
    q.add_argument("--arm", required=True, choices=rn.ARMS_NEW)
    q.add_argument("--root", default=str(ROOT))
    q.add_argument("--n-micro", type=int, default=512)
    q.add_argument("--no-compile", dest="compile", action="store_false")
    q.add_argument("--resume-every", type=int, default=25)
    q = sub.add_parser("hcheck")
    q.add_argument("--out", required=True)
    q.add_argument("--root", default=str(ROOT))
    a = p.parse_args(argv)
    return {"train": train, "hcheck": hcheck}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
