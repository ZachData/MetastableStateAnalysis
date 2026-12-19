"""
trackC_writeup/c8ps3t_train.py — C8′ (s3t)'s runs (`design-C8ps3t.md`, X6c, X6's seventh and last unit, Blocked 241,
the user's 2026-12-17): F256 / G256 split by m and v. A0's 256 weights on the third order with BK_3's recipe; the
optimiser at one foreign 256 state (the v source) with its **m** replaced, tensor by tensor, by the other's; the step
counter 256's. (s3f)'s XF (F's m and v) and (s3g)'s XG (G's m and v) are the 2 × 2's diagonal; these four runs are its
off-diagonal cells and their flat controls. The table is data (`RUNS`: m source, v source, high-rate window), so a
further pair of sources is a row, not a fourth copy ((s3g) Parked (i)). (s3m)'s `mix`, `check_mix`, `check_source`
and `rate`'s window are imported, not edited, so (s3m)'s run hashes stay valid. Each run is bound to both sources'
full sha256 (checked before the mix, written into ``meta.json``).

| run | m at start | v at start | rate (factor on 1e-3 at update s) | trained | saves |
|---|---|---|---|---|---|
| XFG_3 | F256's | G256's | 1.58 at 257–272, then 1 | 256 → 352 | 272, 280–352 |
| XFG0_3 | F256's | G256's | 1 | 256 → 352 | 280–352 |
| XGF_3 | G256's | F256's | 1.58 at 257–272, then 1 | 256 → 352 | 272, 280–352 |
| XGF0_3 | G256's | F256's | 1 | 256 → 352 | 280–352 |

    python -m trackC_writeup.c8ps3t_train train --run XFG_3     # ≈ 43 GPU-min each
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
from trackC_writeup import c8pm_train as mt
from trackC_writeup import c8pn_train as nt
from trackC_writeup import c8ps3m_train as tm
from trackC_writeup import c8ps3v_train as tv

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/s3t")
HDD = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p")
SEED_ORDER, EARLY, SPAN, FACTOR = tv.SEED_ORDER, tv.EARLY, tv.SPAN, tv.FACTOR      # 2, 256, 16, 1.58
UNTIL = tm.UNTIL                                                                  # 352
#: source → (its whole 256 state, the sha256 prefix recorded for it: X19f's gate, `status-C.md` "X19f")
SOURCES = {"F256": (HDD / "s3f" / "F256" / "state256.pt", "1b50632026ff"),
           "G256": (HDD / "s3g" / "G256" / "state256.pt", "2fcad48e4259")}
#: run → (m's source, v's source, whether 1.58 × the peak over 257–272)
RUNS = {"XFG_3": ("F256", "G256", True), "XFG0_3": ("F256", "G256", False),
        "XGF_3": ("G256", "F256", True), "XGF0_3": ("G256", "F256", False)}
CONTROL = {"XFG_3": "XFG0_3", "XGF_3": "XGF0_3"}


class C8ps3tTrainRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps3t_train.py").read_bytes()).hexdigest()[:12]


def codes() -> dict:
    return {"c8ps3t_train": code_sha(), "c8ps3m_train": tm.code_sha(),
            **{k: v for k, v in tv.codes().items() if k != "c8ps3v_train"}, "c8ps3v_train": tv.code_sha()}


def high(run: str) -> tuple:
    return tuple(range(EARLY + 1, EARLY + SPAN + 1)) if RUNS[run][2] else ()


def saves(run: str) -> tuple:
    return ((EARLY + SPAN,) if RUNS[run][2] else ()) + tuple(EARLY + o for o in (24, 32, 48, 64, 80, 96))


def rate(run: str, s: int) -> float:
    """The factor on the peak at update s: 1.58 at the run's high-rate updates, else 1."""
    if run not in RUNS:
        raise C8ps3tTrainRefused(f"run {run}")
    if not EARLY < s <= UNTIL:
        raise C8ps3tTrainRefused(f"{run}: update {s} outside {EARLY + 1}–{UNTIL}")
    return FACTOR if s in high(run) else 1.0


def check_table() -> None:
    """Each arm and its control share both sources; the two arms take opposite sources for m and v."""
    for arm, ctl in CONTROL.items():
        if RUNS[arm][:2] != RUNS[ctl][:2] or not RUNS[arm][2] or RUNS[ctl][2]:
            raise C8ps3tTrainRefused(f"{arm} / {ctl}: {RUNS[arm]} against {RUNS[ctl]}")
    a, b = (RUNS[r][:2] for r in CONTROL)
    if a != b[::-1] or a[0] == a[1]:
        raise C8ps3tTrainRefused(f"the arms' sources {a}, {b} are not the off-diagonal pair")


def _load_source(name: str, device):
    import torch
    p, prefix = SOURCES[name]
    sha = tm.check_source(p, prefix)
    st = torch.load(p, map_location=device, weights_only=False)
    if int(st["step"]) != EARLY or st.get("arm") != name or not (p.parent / "done.json").exists():
        raise C8ps3tTrainRefused(f"{p}: step {st.get('step')}, arm {st.get('arm')}, or no done.json")
    return st, {"path": str(p), "sha256": sha, "code": st.get("code")}


def _start_state(run: str, device):
    """The run's model and optimiser before its first update: A0's 256 weights, v's source's state with m's source's
    first moment; the sources' digests and the mix checked bit for bit."""
    from trackC_writeup import c8_causal as cc8
    m_name, v_name, _ = RUNS[run]
    m_st, m_info = _load_source(m_name, device)
    v_st, v_info = _load_source(v_name, device)
    model, opt, s0 = cc8._init_state("BKup", device, ROOT / run)       # A0's 256 (+ B_K's moments, replaced below)
    if s0 != EARLY:
        raise C8ps3tTrainRefused(f"init at {s0}, not {EARLY}")
    w_src = {k: v.clone() for k, v in model.state_dict().items()}
    opt.load_state_dict(tm.mix(v_st["opt"], m_st["opt"], "m"))
    chk = tm.check_mix(model, opt, w_src, v_st["opt"], m_st["opt"], "m")
    return model, opt, {"mix": chk, "sources": {"m": {"name": m_name, **m_info}, "v": {"name": v_name, **v_info}}}


def train(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c8p
    from trackC_writeup import c4pdf_train as pt
    run = a.run
    if run not in RUNS:
        raise C8ps3tTrainRefused(f"run {run}")
    check_table()
    base = json.loads((tv.HDD / tv.BASE[1] / "meta.json").read_text())
    if list(base.get("init", [])[:2]) != ["A0", EARLY] or base.get("seed_order") != SEED_ORDER \
            or float(base.get("factor", -1)) != 1.0 or base.get("window") is not None:
        raise C8ps3tTrainRefused(f"BK_3's meta.json: init {base.get('init')}, seed {base.get('seed_order')}, "
                                 f"factor {base.get('factor')}, window {base.get('window')}")
    root = Path(a.root).resolve()
    s0, upto, sv = EARLY, UNTIL, saves(run)
    d = nt.arm_dir(root, run)
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    tg.refuse_if_marked(d)
    torch, device = ct._torch()
    import transformers
    rows = ct.open_rows(ct.ROOT)
    perm = mt.order(SEED_ORDER)
    hook = mt.check_hook(rows, perm)
    if hook["perm_sha256"] != base.get("perm_sha256"):
        raise C8ps3tTrainRefused(f"order {hook['perm_sha256']} is not BK_3's ({base.get('perm_sha256')})")
    if a.n_micro != base.get("n_micro") or a.compile != base.get("compile"):
        raise C8ps3tTrainRefused(f"n_micro {a.n_micro}, compile {a.compile}: BK_3 ran {base.get('n_micro')}, "
                                 f"{base.get('compile')}")
    print(json.dumps({"hook": "pass", "run": run, **hook}), flush=True)
    model, opt, start_info = _start_state(run, device)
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
    shas = {h: start_info["sources"][h]["sha256"] for h in ("m", "v")}
    if meta_p.exists():
        m0 = json.loads(meta_p.read_text())
        if m0.get("code") != cs or {h: m0.get("sources", {}).get(h, {}).get("sha256") for h in ("m", "v")} != shas:
            raise C8ps3tTrainRefused(f"{run}: meta.json names other code or sources")
    else:
        ct._jdump(meta_p, {"design": "trackC_writeup/design-C8ps3t.md", "arm": run, "code": cs, **start_info,
                           "m_source": RUNS[run][0], "v_source": RUNS[run][1], "high": list(high(run)),
                           "factor": FACTOR if high(run) else 1.0,
                           "rate": f"peak; {FACTOR} x peak at {list(high(run))}" if high(run) else "peak flat",
                           "seed_order": SEED_ORDER, "perm_sha256": hook["perm_sha256"],
                           "n_micro": a.n_micro, "compile": a.compile, "attn": "sdpa",
                           "amp": "bf16 autocast, float32 master", "tf32": False,
                           "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                           "transformers": transformers.__version__,
                           "init": ["A0_256", s0, f"{RUNS[run][1]}'s 256 state with {RUNS[run][0]}'s m"],
                           "data": f"order 3's iterations {s0}-{upto - 1} (seed {SEED_ORDER})",
                           "from": s0, "until": upto, "saves": list(sv)})
    fwd = torch.compile(model) if a.compile else model
    torn = tl.repair_tail(d / "train_log.jsonl")
    log = (d / "train_log.jsonl").open("a")
    log.write(json.dumps({"segment": {"from": start, "until": upto, "code": cs,  # json-writer: per-update JSONL log
                                      "torn_tail": torn, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}}) + "\n")
    c8p._drop_orphans(d, start, sv, log)
    if start == s0 and not (d / "ckpt" / f"step{s0}").exists():
        ct.save_ckpt(model, d / "ckpt" / f"step{s0}")
    t0, last, seg0 = time.time(), start, start

    def save_state(s):
        tmp = state.with_suffix(".tmp")
        torch.save(tl.resume_body(run, cs, model=model.state_dict(), opt=opt.state_dict(), step=s, losses=losses), tmp)
        tmp.replace(state)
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
    p = argparse.ArgumentParser(prog="c8ps3t_train")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("train")
    q.add_argument("--run", required=True, choices=tuple(RUNS))
    q.add_argument("--root", default=str(ROOT))
    q.add_argument("--n-micro", type=int, default=512)
    q.add_argument("--no-compile", dest="compile", action="store_false")
    q.add_argument("--resume-every", type=int, default=25)
    a = p.parse_args(argv)
    return {"train": train}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
