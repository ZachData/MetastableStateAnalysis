"""
trackC_writeup/c8ps3p_train.py — C8′ (s3p)'s runs (`design-C8ps3p.md`, EXTENDED_STATE X6b): which part of m. (s3m)'s
recipe with T288_3's 288 m swapped into **one group's** tensors only (attn: the attention weight matrices; mlp: the MLP
tensors), B_K's 256 m elsewhere and B_K's 256 v everywhere, the step counter 256's. Groups are
`c8ps3f_beside.group_of_name` over the optimiser's own parameter order. (s3m)'s helpers are imported, not edited, so
its run hashes stay valid. Pushed with its tests before any update.

| run | m at start | v at start | rate (factor on 1e-3 at update s) | trained | saves |
|---|---|---|---|---|---|
| XMa_3 | T288_3's on attn, B_K's elsewhere | B_K's 256 | 1.58 at 257–272, then 1 | 256 → 352 | 272, 280–352 |
| XMa0_3 | as XMa_3 | B_K's 256 | 1 | 256 → 352 | 280–352 |
| XMl_3 | T288_3's on mlp, B_K's elsewhere | B_K's 256 | 1.58 at 257–272, then 1 | 256 → 352 | 272, 280–352 |
| XMl0_3 | as XMl_3 | B_K's 256 | 1 | 256 → 352 | 280–352 |

    python -m trackC_writeup.c8ps3p_train train --run XMa_3     # ≈ 43 GPU-min each
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from core import train_guard as tg
from trackA_force.a1a import REPO
from trackC_writeup import c4_train as ct
from trackC_writeup import c8_trainlog as tl
from trackC_writeup import c8pm_train as mt
from trackC_writeup import c8pn_train as nt
from trackC_writeup import c8ps3m_train as tm
from trackC_writeup import c8ps3v_train as tv

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/s3p")
SEED_ORDER, EARLY, SPAN, FACTOR, UNTIL = tm.SEED_ORDER, tm.EARLY, tm.SPAN, tm.FACTOR, tm.UNTIL
FOREIGN, FOREIGN_SHA, OWN_SHA = tm.FOREIGN, tm.FOREIGN_SHA, tm.OWN_SHA
M, V = tm.HALF["m"], tm.HALF["v"]
GROUP_COUNTS = {"attn": 12, "mlp": 24, "other": 40}
#: run → (the group whose m is taken from T288_3's 288, whether 1.58 × the peak over 257–272)
RUNS = {"XMa_3": ("attn", True), "XMa0_3": ("attn", False), "XMl_3": ("mlp", True), "XMl0_3": ("mlp", False)}
CONTROL = {"XMa_3": "XMa0_3", "XMl_3": "XMl0_3"}


class C8ps3pTrainRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps3p_train.py").read_bytes()).hexdigest()[:12]


def codes() -> dict:
    return {"c8ps3p_train": code_sha(), **tm.codes()}


def high(run: str) -> tuple:
    return tuple(range(EARLY + 1, EARLY + SPAN + 1)) if RUNS[run][1] else ()


def saves(run: str) -> tuple:
    return ((EARLY + SPAN,) if RUNS[run][1] else ()) + tuple(EARLY + o for o in (24, 32, 48, 64, 80, 96))


def rate(run: str, s: int) -> float:
    if run not in RUNS:
        raise C8ps3pTrainRefused(f"run {run}")
    if not EARLY < s <= UNTIL:
        raise C8ps3pTrainRefused(f"{run}: update {s} outside {EARLY + 1}–{UNTIL}")
    return FACTOR if s in high(run) else 1.0


def groups_of(names: Sequence[str], group_of: Callable[[str], str]) -> dict:
    """Optimiser index → group, refusing unless the counts are the design's (12 / 24 / 40)."""
    g = {i: group_of(n) for i, n in enumerate(names)}
    got = {k: sum(1 for v in g.values() if v == k) for k in GROUP_COUNTS}
    if got != GROUP_COUNTS or len(g) != sum(GROUP_COUNTS.values()):
        raise C8ps3pTrainRefused(f"group counts {got} over {len(g)} tensors, not {GROUP_COUNTS}")
    return g


def mix_group(own: dict, foreign: dict, groups: dict, group: str) -> dict:
    """B_K's state dict with m replaced by the foreign state's on the tensors of ``group`` only; v, the other groups'
    m and the step counters kept. Refuses unless both states hold the same parameters and shapes."""
    if group not in GROUP_COUNTS:
        raise C8ps3pTrainRefused(f"group {group}")
    if set(own["state"]) != set(foreign["state"]) or not own["state"] or set(own["state"]) != set(groups):
        raise C8ps3pTrainRefused(f"states hold {len(own['state'])} and {len(foreign['state'])} parameters, "
                                 f"groups {len(groups)}")
    if [len(g["params"]) for g in own["param_groups"]] != [len(g["params"]) for g in foreign["param_groups"]]:
        raise C8ps3pTrainRefused("param groups differ")
    out = copy.deepcopy(own)
    for i, st in out["state"].items():
        if groups[i] != group:
            continue
        f = foreign["state"][i][M]
        if tuple(f.shape) != tuple(st[M].shape):
            raise C8ps3pTrainRefused(f"param {i}: m shape {tuple(f.shape)} against {tuple(st[M].shape)}")
        st[M] = f.clone()
    return out


def check_mix_group(model, opt, w_src: dict, own: dict, foreign: dict, groups: dict, group: str,
                    step: int = EARLY) -> dict:
    """After the mix: every weight its source's; m the foreign state's on ``group`` and B_K's elsewhere; v B_K's
    everywhere; all bit for bit; every step counter ``step``. Refuses otherwise."""
    import torch
    sd = model.state_dict()
    if set(sd) != set(w_src):
        raise C8ps3pTrainRefused("weights: other keys than the source's")
    bad_w = [k for k in sd if not torch.equal(sd[k].detach().cpu(), w_src[k].detach().cpu())]
    got = opt.state_dict()["state"]
    bad = []
    for i, st in got.items():
        m_src = foreign if groups[i] == group else own
        if not torch.equal(st[M].detach().cpu(), m_src["state"][i][M].detach().cpu()):
            bad.append((i, "m"))
        if not torch.equal(st[V].detach().cpu(), own["state"][i][V].detach().cpu()):
            bad.append((i, "v"))
    steps = {int(float(v["step"])) for v in got.values()}
    if bad_w or bad or steps != {step} or len(got) != len(own["state"]):
        raise C8ps3pTrainRefused(f"mix not exact: weights {bad_w[:3]}, moments {bad[:3]}, steps {steps}")
    n_sw = sum(1 for i in got if groups[i] == group)
    return {"weights_bit_equal": True, "moments_bit_equal": True, "n_params": len(got), "opt_step": sorted(steps),
            "foreign_group": group, "n_swapped": n_sw}


def m_share(state: dict, groups: dict) -> dict:
    """Each group's share of Σ‖m‖² in an optimiser state (the design's beside)."""
    tot = {k: 0.0 for k in GROUP_COUNTS}
    for i, st in state["state"].items():
        tot[groups[i]] += float(st[M].double().pow(2).sum())
    s = sum(tot.values())
    return {k: v / s for k, v in tot.items()}


def _start_state(run: str, device):
    from trackC_writeup import c4pdf_bk as bk
    from trackC_writeup import c8_causal as cc8
    from trackC_writeup import c8ps3f_beside as fb
    import torch
    own_p = bk.REBUILD / "A0" / "resume.pt"
    shas = {"own": tm.check_source(own_p, OWN_SHA), "foreign": tm.check_source(FOREIGN, FOREIGN_SHA)}
    model, opt, s0 = cc8._init_state("BKup", device, ROOT / run)
    if s0 != EARLY:
        raise C8ps3pTrainRefused(f"init at {s0}, not {EARLY}")
    st = torch.load(FOREIGN, map_location=device, weights_only=False)
    if int(st["step"]) != tv.LATE or st.get("arm") != tv.REPLAY:
        raise C8ps3pTrainRefused(f"{FOREIGN}: step {st.get('step')}, arm {st.get('arm')}")
    names = fb.optimizer_names(model, opt)
    groups = groups_of(names, fb.group_of_name)
    w_src = {k: v.clone() for k, v in model.state_dict().items()}
    own = bk._moments(device)
    group = RUNS[run][0]
    opt.load_state_dict(mix_group(own, st["opt"], groups, group))
    chk = check_mix_group(model, opt, w_src, own, st["opt"], groups, group)
    info = {"mix": chk, "swapped_names": [names[i] for i in sorted(groups) if groups[i] == group],
            "m_share": {"own": m_share(own, groups), "foreign": m_share(st["opt"], groups)},
            "sources": {"own": str(own_p), "own_sha256": shas["own"], "foreign": str(FOREIGN),
                        "foreign_sha256": shas["foreign"], "replay_code": st.get("code")}}
    return model, opt, info


def train(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c8p
    from trackC_writeup import c4pdf_train as pt
    run = a.run
    if run not in RUNS:
        raise C8ps3pTrainRefused(f"run {run}")
    base = json.loads((tv.HDD / tv.BASE[1] / "meta.json").read_text())
    if list(base.get("init", [])[:2]) != ["A0", EARLY] or base.get("seed_order") != SEED_ORDER \
            or float(base.get("factor", -1)) != 1.0 or base.get("window") is not None:
        raise C8ps3pTrainRefused(f"BK_3's meta.json: init {base.get('init')}, seed {base.get('seed_order')}, "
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
        raise C8ps3pTrainRefused(f"order {hook['perm_sha256']} is not BK_3's ({base.get('perm_sha256')})")
    if a.n_micro != base.get("n_micro") or a.compile != base.get("compile"):
        raise C8ps3pTrainRefused(f"n_micro {a.n_micro}, compile {a.compile}: BK_3 ran {base.get('n_micro')}, "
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
    if meta_p.exists():
        m0 = json.loads(meta_p.read_text())
        if m0.get("code") != cs or m0.get("sources", {}).get("foreign_sha256") != start_info["sources"]["foreign_sha256"] \
                or m0.get("sources", {}).get("own_sha256") != start_info["sources"]["own_sha256"]:
            raise C8ps3pTrainRefused(f"{run}: meta.json names other code or sources")
    else:
        ct._jdump(meta_p, {"design": "trackC_writeup/design-C8ps3p.md", "arm": run, "code": cs, **start_info,
                           "foreign_group": RUNS[run][0], "high": list(high(run)), "factor": FACTOR if high(run) else 1.0,
                           "rate": f"peak; {FACTOR} x peak at {list(high(run))}" if high(run) else "peak flat",
                           "seed_order": SEED_ORDER, "perm_sha256": hook["perm_sha256"],
                           "n_micro": a.n_micro, "compile": a.compile, "attn": "sdpa",
                           "amp": "bf16 autocast, float32 master", "tf32": False,
                           "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                           "transformers": transformers.__version__,
                           "init": ["A0_256", s0, f"B_K's 256 state with T288_3's m on {RUNS[run][0]}"],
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
    p = argparse.ArgumentParser(prog="c8ps3p_train")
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
