"""
trackC_writeup/c8ps3q_train.py — C8′ (s3q)'s runs (`design-C8ps3q.md`, EXTENDED_STATE X6d): does any change of m break
the pairing? (s3p)'s recipe (B_K's 256 state, A0's 256 weights, B_K's v everywhere, step counter 256, 1.58 × the peak
at 257–272) with one change per run. (s3p)'s helpers are imported, not edited, so its run hashes stay valid. Pushed
with its tests before any update.

| run | m at start | trained | saves |
|---|---|---|---|
| XMr_3 | MLP tensors: B_K's m_i + δ_i, δ_i random of size ‖f_i − o_i‖ (seed 0); B_K's elsewhere | 256 → 352 | 272, 280–352 |
| XMo_3 | T288_3's m on the 40 "other" tensors, B_K's elsewhere | 256 → 352 | 272, 280–352 |

    python -m trackC_writeup.c8ps3q_train train --run XMr_3     # ≈ 43 GPU-min each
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
from typing import Optional, Sequence

import numpy as np

from core import train_guard as tg
from trackA_force.a1a import REPO
from trackC_writeup import c4_train as ct
from trackC_writeup import c8_trainlog as tl
from trackC_writeup import c8pm_train as mt
from trackC_writeup import c8pn_train as nt
from trackC_writeup import c8ps3p_train as tp
from trackC_writeup import c8ps3v_train as tv

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/s3q")
SEED_ORDER, EARLY, SPAN, FACTOR, UNTIL = tp.SEED_ORDER, tp.EARLY, tp.SPAN, tp.FACTOR, tp.UNTIL
FOREIGN, FOREIGN_SHA, OWN_SHA = tp.FOREIGN, tp.FOREIGN_SHA, tp.OWN_SHA
M, V = tp.M, tp.V
GROUP_COUNTS = tp.GROUP_COUNTS
SEED_DELTA = 0
SIZE_TOL = 1e-4
#: run → (its group, "random" = B_K's m plus a random change of the swap's size; "swap" = T288_3's m)
RUNS = {"XMr_3": ("mlp", "random"), "XMo_3": ("other", "swap")}


class C8ps3qTrainRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps3q_train.py").read_bytes()).hexdigest()[:12]


def codes() -> dict:
    return {"c8ps3q_train": code_sha(), **tp.codes()}


def high(run: str) -> tuple:
    if run not in RUNS:
        raise C8ps3qTrainRefused(f"run {run}")
    return tuple(range(EARLY + 1, EARLY + SPAN + 1))


def saves(run: str) -> tuple:
    return (EARLY + SPAN,) + tuple(EARLY + o for o in (24, 32, 48, 64, 80, 96))


def rate(run: str, s: int) -> float:
    if run not in RUNS:
        raise C8ps3qTrainRefused(f"run {run}")
    if not EARLY < s <= UNTIL:
        raise C8ps3qTrainRefused(f"{run}: update {s} outside {EARLY + 1}–{UNTIL}")
    return FACTOR if s in high(run) else 1.0


def mix_random(own: dict, foreign: dict, groups: dict, group: str, seed: int = SEED_DELTA) -> dict:
    """B_K's state dict with each ``group`` tensor's m replaced by o_i + δ_i, δ_i = z_i ‖f_i − o_i‖ / ‖z_i‖, z_i standard
    normal from one CPU generator seeded ``seed``, drawn in optimiser order (sorted index). v, the other groups' m and
    the step counters kept. Refuses unless both states hold the same parameters and shapes."""
    import torch
    if group not in GROUP_COUNTS:
        raise C8ps3qTrainRefused(f"group {group}")
    if set(own["state"]) != set(foreign["state"]) or not own["state"] or set(own["state"]) != set(groups):
        raise C8ps3qTrainRefused(f"states hold {len(own['state'])} and {len(foreign['state'])} parameters, "
                                 f"groups {len(groups)}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    out = copy.deepcopy(own)
    for i in sorted(out["state"]):
        if groups[i] != group:
            continue
        o, f = own["state"][i][M], foreign["state"][i][M]
        if tuple(f.shape) != tuple(o.shape):
            raise C8ps3qTrainRefused(f"param {i}: m shape {tuple(f.shape)} against {tuple(o.shape)}")
        size = float((f.double() - o.double()).norm())
        z = torch.randn(tuple(o.shape), generator=gen, dtype=torch.float64)
        d = z * (size / float(z.norm()))
        out["state"][i][M] = (o.double().cpu() + d).to(dtype=o.dtype, device=o.device)
    return out


def mix(own: dict, foreign: dict, groups: dict, run: str) -> dict:
    group, mode = RUNS[run]
    return mix_random(own, foreign, groups, group) if mode == "random" else tp.mix_group(own, foreign, groups, group)


def delta_stats(own: dict, foreign: dict, mixed: dict, groups: dict, group: str) -> dict:
    """Per tensor of ``group``: ‖m_i − o_i‖ / ‖f_i − o_i‖ and cos(m_i − o_i, f_i − o_i)."""
    ratio, cos = [], []
    for i in sorted(groups):
        if groups[i] != group:
            continue
        o = own["state"][i][M].double().cpu()
        d = mixed["state"][i][M].double().cpu() - o
        w = foreign["state"][i][M].double().cpu() - o
        ratio.append(float(d.norm() / w.norm()))
        cos.append(float((d.flatten() @ w.flatten()) / (d.norm() * w.norm())))
    return {"size_ratio": [min(ratio), max(ratio)], "cos_with_swap": [min(cos), max(cos)],
            "max_abs_cos": max(abs(c) for c in cos), "n": len(ratio)}


def check_mix(model, opt, w_src: dict, own: dict, foreign: dict, groups: dict, run: str, step: int = EARLY) -> dict:
    """After the mix: weights their source's; v B_K's; m off the group B_K's; on the group T288_3's (swap) or the mix
    rebuilt from the seed (random), all bit for bit; every step counter ``step``; for a random run each size ratio
    within SIZE_TOL of 1. Refuses otherwise."""
    import torch
    group, mode = RUNS[run]
    if mode == "swap":
        return {**tp.check_mix_group(model, opt, w_src, own, foreign, groups, group, step), "mode": mode}
    want = mix_random(own, foreign, groups, group)
    sd = model.state_dict()
    if set(sd) != set(w_src):
        raise C8ps3qTrainRefused("weights: other keys than the source's")
    bad_w = [k for k in sd if not torch.equal(sd[k].detach().cpu(), w_src[k].detach().cpu())]
    got = opt.state_dict()["state"]
    bad = []
    for i, st in got.items():
        if not torch.equal(st[M].detach().cpu(), want["state"][i][M].detach().cpu()):
            bad.append((i, "m"))
        if not torch.equal(st[V].detach().cpu(), own["state"][i][V].detach().cpu()):
            bad.append((i, "v"))
    steps = {int(float(v["step"])) for v in got.values()}
    ds = delta_stats(own, foreign, want, groups, group)
    if bad_w or bad or steps != {step} or len(got) != len(own["state"]) \
            or not all(abs(r - 1) <= SIZE_TOL for r in ds["size_ratio"]):
        raise C8ps3qTrainRefused(f"mix not exact: weights {bad_w[:3]}, moments {bad[:3]}, steps {steps}, "
                                 f"size ratios {ds['size_ratio']}")
    return {"weights_bit_equal": True, "moments_bit_equal": True, "n_params": len(got), "opt_step": sorted(steps),
            "foreign_group": group, "n_swapped": ds["n"], "mode": mode, "seed": SEED_DELTA, "delta": ds}


def _start_state(run: str, device):
    from trackC_writeup import c4pdf_bk as bk
    from trackC_writeup import c8_causal as cc8
    from trackC_writeup import c8ps3f_beside as fb
    from trackC_writeup import c8ps3m_train as tm
    import torch
    own_p = bk.REBUILD / "A0" / "resume.pt"
    shas = {"own": tm.check_source(own_p, OWN_SHA), "foreign": tm.check_source(FOREIGN, FOREIGN_SHA)}
    model, opt, s0 = cc8._init_state("BKup", device, ROOT / run)
    if s0 != EARLY:
        raise C8ps3qTrainRefused(f"init at {s0}, not {EARLY}")
    st = torch.load(FOREIGN, map_location=device, weights_only=False)
    if int(st["step"]) != tv.LATE or st.get("arm") != tv.REPLAY:
        raise C8ps3qTrainRefused(f"{FOREIGN}: step {st.get('step')}, arm {st.get('arm')}")
    names = fb.optimizer_names(model, opt)
    groups = tp.groups_of(names, fb.group_of_name)
    w_src = {k: v.clone() for k, v in model.state_dict().items()}
    own = bk._moments(device)
    group = RUNS[run][0]
    opt.load_state_dict(mix(own, st["opt"], groups, run))
    chk = check_mix(model, opt, w_src, own, st["opt"], groups, run)
    info = {"mix": chk, "swapped_names": [names[i] for i in sorted(groups) if groups[i] == group],
            "m_share": {"own": tp.m_share(own, groups), "foreign": tp.m_share(st["opt"], groups)},
            "sources": {"own": str(own_p), "own_sha256": shas["own"], "foreign": str(FOREIGN),
                        "foreign_sha256": shas["foreign"], "replay_code": st.get("code")}}
    return model, opt, info


def train(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c8p
    from trackC_writeup import c4pdf_train as pt
    run = a.run
    if run not in RUNS:
        raise C8ps3qTrainRefused(f"run {run}")
    base = json.loads((tv.HDD / tv.BASE[1] / "meta.json").read_text())
    if list(base.get("init", [])[:2]) != ["A0", EARLY] or base.get("seed_order") != SEED_ORDER \
            or float(base.get("factor", -1)) != 1.0 or base.get("window") is not None:
        raise C8ps3qTrainRefused(f"BK_3's meta.json: init {base.get('init')}, seed {base.get('seed_order')}, "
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
        raise C8ps3qTrainRefused(f"order {hook['perm_sha256']} is not BK_3's ({base.get('perm_sha256')})")
    if a.n_micro != base.get("n_micro") or a.compile != base.get("compile"):
        raise C8ps3qTrainRefused(f"n_micro {a.n_micro}, compile {a.compile}: BK_3 ran {base.get('n_micro')}, "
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
            raise C8ps3qTrainRefused(f"{run}: meta.json names other code or sources")
    else:
        ct._jdump(meta_p, {"design": "trackC_writeup/design-C8ps3q.md", "arm": run, "code": cs, **start_info,
                           "foreign_group": RUNS[run][0], "mode": RUNS[run][1], "seed_delta": SEED_DELTA,
                           "high": list(high(run)), "factor": FACTOR,
                           "rate": f"peak; {FACTOR} x peak at {list(high(run))}",
                           "seed_order": SEED_ORDER, "perm_sha256": hook["perm_sha256"],
                           "n_micro": a.n_micro, "compile": a.compile, "attn": "sdpa",
                           "amp": "bf16 autocast, float32 master", "tf32": False,
                           "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                           "transformers": transformers.__version__,
                           "init": ["A0_256", s0, f"B_K's 256 state, {RUNS[run][1]} m on {RUNS[run][0]}"],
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
    p = argparse.ArgumentParser(prog="c8ps3q_train")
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
