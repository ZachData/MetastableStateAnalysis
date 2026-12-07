"""
trackC_writeup/c8ps2.py — C8′ (s2): the optimizer's view of the onsets (`design-C8ps2.md`).
Re-runs of the twin (T, BK_3's recipe), the early 1.58 arm (E, BKd158_3's) and the late 1.58 arm
(L, BKLd158_3's, branched from T's full state at 288) that log per update the successive-gradient
cosine c_g, the successive-update cosine c_u, the sign-flip fraction f, per-group gradient norms and
the two-size noise scale; λ and λ_P at saved states by U2's instrument. Rules: ``r_bounce``,
``r_flip``, ``read_rules`` (tested in `tests/test_trackC_c8ps2.py`).

    python -m trackC_writeup.c8ps2 train --run T      # ≈ 29 GPU-min (then E; L after T)
    python -m trackC_writeup.c8ps2 lam --out <dir>    # ≈ 10 GPU-min
    python -m trackC_writeup.c8ps2 read --out <dir>   # CPU
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from core import train_guard as tg
from trackA_force.a1a import REPO

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/s2")
HDD = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p")
FROM, LATE_FROM, SPAN, UNTIL = 256, 288, 16, 320
FACTOR = {"T": 1.0, "E": 1.58, "L": 1.58}
WINDOW = {"T": None, "E": (257, 272), "L": (289, 304)}
START = {"T": FROM, "E": FROM, "L": LATE_FROM}
SAVES = {"T": (272, 288, 304, 320), "E": (272, 288, 304, 320), "L": (304, 320)}
ORIG = {"T": HDD / "n2/BK_3", "E": HDD / "p/BKd158_3", "L": HDD / "pp/BKLd158_3"}
RERUN_TWIN = HDD / "pnull/BK_3"                  # BK_3b, (p‴)'s re-run of the twin
W_E, W_L = (258, 272), (290, 304)                # the successive pairs inside each window
BOUNCE, FLIP = 0.1, 0.05
LAM_JOBS = (("T", 256), ("T", 288), ("E", 272), ("E", 288), ("L", 304))
ETA = 1e-3
R_LAM256 = 100.4                                 # (r)'s raw λ at 256, same state and batch
LAM_RTOL = 0.01
# The λ rows read are pinned (CodeRabbit on #472): the writer's hash when 2026-12-07-s2/lam.jsonl was
# made, and U2's held batch. A new lam run records c8_sharp.py's hash too and must match it on resume.
LAM_CODES_APPROVED = ("73b1ad4662a8",)
HELD_BATCH = "2617595f45392fb7dddc7ec1f2a2499306bf390c63afea07d06c603e37679f1a"


def sharp_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8_sharp.py").read_bytes()).hexdigest()[:12]
GN_RTOL = 1e-5
GAP_X = 3.0

EARLY_ONLY = "the early overshoot bounces, the late does not"
BOTH = "both bounce"
LATE_ONLY = "only the late bounces"
NEITHER = "neither bounces"
F_EARLY_ONLY = "early flips more, late not"
F_BOTH = "both flip more"
F_LATE_ONLY = "only late flips more"
F_NEITHER = "neither flips more"
CHECK_FAILED = "descriptive (a check failed)"


class C8ps2Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps2.py").read_bytes()).hexdigest()[:12]


def rate(run: str, s: int) -> float:
    if run not in FACTOR:
        raise C8ps2Refused(f"run {run}")
    if not START[run] < s <= UNTIL:
        raise C8ps2Refused(f"{run}: update {s} outside {START[run] + 1}–{UNTIL}")
    w = WINDOW[run]
    return FACTOR[run] if w is not None and w[0] <= s <= w[1] else 1.0


# ---------------------------------------------------------------- the statistics (pure on tensors)

def _group(name: str) -> str:
    from trackC_writeup import c8ps1 as s1
    b, _ = s1.where(name)
    return "E" if b is None else f"B{b}"


class Stats:
    """Per-update statistics from the gradients ``step_once`` already holds."""

    def __init__(self, names: Sequence[str]):
        self.names = list(names)
        self.groups = [_group(n) for n in self.names]
        self.prev_g = None
        self.prev_u = None

    @staticmethod
    def _dot(a, b) -> float:
        return float(sum(float((x.double() * y.double()).sum()) for x, y in zip(a, b)))

    def take(self, g: Sequence, g_half: Sequence, u: Sequence, rows: int) -> dict:
        import torch
        gg = self._dot(g, g)
        per = {}
        for grp, x in zip(self.groups, g):
            per[grp] = per.get(grp, 0.0) + float((x.double() ** 2).sum())
        out = {"g_norm": math.sqrt(gg), "g_norm_group": {k: math.sqrt(v) for k, v in sorted(per.items())}}
        if self.prev_g is not None:
            out["c_g"] = self._dot(g, self.prev_g) / math.sqrt(gg * self._dot(self.prev_g, self.prev_g))
            both = diff = 0
            for x, y in zip(g, self.prev_g):
                nz = (x != 0) & (y != 0)
                both += int(nz.sum())
                diff += int((nz & (torch.sign(x) != torch.sign(y))).sum())
            out["f"] = diff / both if both else float("nan")
        if self.prev_u is not None:
            out["c_u"] = self._dot(u, self.prev_u) / math.sqrt(self._dot(u, u) * self._dot(self.prev_u, self.prev_u))
        # two-size noise scale: halves G1 = 2 g_half, G2 = 2 (g − g_half) of b = rows/2; G_B = g
        g1 = [2 * h for h in g_half]
        g2 = [2 * (x - h) for x, h in zip(g, g_half)]
        Gb2 = 0.5 * (self._dot(g1, g1) + self._dot(g2, g2))
        b, B = rows / 2, rows
        G2 = (B * gg - b * Gb2) / (B - b)
        S = (Gb2 - gg) / (1 / b - 1 / B)
        out.update(G2_est=G2, trS_est=S, B_simple=S / G2 if G2 > 0 else float("nan"))
        self.prev_g = [x.detach().clone() for x in g]
        self.prev_u = [x.detach().clone() for x in u]
        return out


def step_stats(fwd, model, opt, rows, lr: float, n_micro: int, st: Stats, amp: bool = True) -> dict:
    """`c4_train.step_once` line for line, plus a copy of the accumulated gradient after half the
    micro-batches and of θ before the step (so the update itself is unchanged)."""
    import torch
    import torch.nn.functional as F
    from trackC_writeup import c4_train as ct
    for g in opt.param_groups:
        g["lr"] = lr
    B = rows.shape[0]
    if B % n_micro or n_micro % 2:
        raise C8ps2Refused(f"batch {B} into {n_micro} micro-batches (an even count)")
    params = [p for _, p in model.named_parameters()]
    mb, tot, half = B // n_micro, 0.0, None
    for k in range(n_micro):
        r = rows[k * mb:(k + 1) * mb]
        x, y = r[:, :-1], r[:, 1:]
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
            logits = fwd(input_ids=x).logits
        lg = logits if logits.dtype == torch.float64 else logits.float()
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        (loss / n_micro).backward()
        tot += float(loss.detach()) / n_micro
        if k == n_micro // 2 - 1:
            half = [p.grad.detach().clone() for p in params]
    g = [p.grad.detach().clone() for p in params]       # pre-clip: the mean gradient over the batch
    before = [p.detach().clone() for p in params]
    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), ct.CLIP))
    opt.step()
    opt.zero_grad(set_to_none=True)
    u = [p.detach() - b0 for p, b0 in zip(params, before)]
    s = st.take(g, half, u, B)
    del before, u, half, g
    return {"lr": lr, "loss": tot, "grad_norm": gn, **s}


# ---------------------------------------------------------------- the rules (pure)

def window_mean(log: Mapping[int, Mapping], key: str, w) -> float:
    v = [log[s][key] for s in range(w[0], w[1] + 1)]
    if any(x is None or not np.isfinite(x) for x in v):
        raise C8ps2Refused(f"{key} missing or non-finite over {w}")
    return float(np.mean(v))


def r_bounce(ok: bool, dE: float, dL: float, thr: float = BOUNCE) -> str:
    if not ok:
        return CHECK_FAILED
    e, l_ = dE < -thr, dL < -thr
    return {(True, False): EARLY_ONLY, (True, True): BOTH, (False, True): LATE_ONLY, (False, False): NEITHER}[(e, l_)]


def r_flip(ok: bool, dE: float, dL: float, thr: float = FLIP) -> str:
    if not ok:
        return CHECK_FAILED
    e, l_ = dE > thr, dL > thr
    return {(True, False): F_EARLY_ONLY, (True, True): F_BOTH, (False, True): F_LATE_ONLY,
            (False, False): F_NEITHER}[(e, l_)]


def read_rules(logs: Mapping[str, Mapping[int, Mapping]], ok: bool) -> dict:
    T, E, L = logs["T"], logs["E"], logs["L"]
    d = {}
    for key in ("c_g", "f", "c_u"):
        d[key] = {"E": window_mean(E, key, W_E), "T_on_E": window_mean(T, key, W_E),
                  "L": window_mean(L, key, W_L), "T_on_L": window_mean(T, key, W_L),
                  "T_sd_E": float(np.std([T[s][key] for s in range(W_E[0], W_E[1] + 1)], ddof=1)),
                  "T_sd_L": float(np.std([T[s][key] for s in range(W_L[0], W_L[1] + 1)], ddof=1))}
        d[key]["dE"] = d[key]["E"] - d[key]["T_on_E"]
        d[key]["dL"] = d[key]["L"] - d[key]["T_on_L"]
    return {"windows": {"W_E": list(W_E), "W_L": list(W_L)}, "stats": d,
            "R_bounce": r_bounce(ok, d["c_g"]["dE"], d["c_g"]["dL"]),
            "R_flip": r_flip(ok, d["f"]["dE"], d["f"]["dL"])}


# ---------------------------------------------------------------- training

def run_dir(run: str) -> Path:
    return ROOT / run


def _orig_log(root: Path) -> dict:
    return {r["step"]: r for r in (json.loads(x) for x in (root / "train_log.jsonl").read_text().splitlines()
                                   if x.strip()) if "step" in r}


def check_origs() -> dict:
    """Each original's meta.json names the recipe re-run here (A0's 256, the third order, the factor
    and window, n_micro and compile)."""
    from trackC_writeup import c8pn2_train as t3
    out = {}
    for run, root in ORIG.items():
        m = json.loads((root / "meta.json").read_text())
        w = m.get("window")
        ok = list(m.get("init", [])[:2]) == ["A0", FROM] and m.get("seed_order") == t3.SEED_ORDER3
        if run == "T":
            ok = ok and m.get("rate") == "peak flat"
        else:
            ok = ok and float(m.get("factor", -1)) == FACTOR[run] and w == list(WINDOW[run])
        if not ok:
            raise C8ps2Refused(f"{root}/meta.json: init {m.get('init')}, factor {m.get('factor')}, window {w}")
        out[run] = {"perm_sha256": m["perm_sha256"], "n_micro": m["n_micro"], "compile": m["compile"]}
    if len({v["perm_sha256"] for v in out.values()}) != 1 or len({v["n_micro"] for v in out.values()}) != 1:
        raise C8ps2Refused(f"the originals differ in order or n_micro: {out}")
    return out


def train(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import transformers
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_train as pt
    from trackC_writeup import c8_causal as cc8
    from trackC_writeup import c8_train as t8
    from trackC_writeup import c8pm_train as mt
    from trackC_writeup import c8pn2_train as t3
    from trackC_writeup import c8pn_train as nt
    run = a.run
    orig = check_origs()[run]
    d = run_dir(run)
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    tg.refuse_if_marked(d)
    if (d / "done.json").exists():
        print(json.dumps({"run": run, "done": True}))
        return 0
    torch_, device = ct._torch()
    rows = ct.open_rows(ct.ROOT)
    perm = t3.order3()
    hook = mt.check_hook(rows, perm)
    if hook["perm_sha256"] != orig["perm_sha256"]:
        raise C8ps2Refused(f"order {hook['perm_sha256']} is not the originals' {orig['perm_sha256']}")
    if run == "L":
        t_state = run_dir("T") / "state288.pt"
        tg.check_readable(run_dir("T"), LATE_FROM)
        model = pt._load_a0_256(device)
        opt = ct.make_opt(model)
        st0 = torch.load(t_state, map_location=device, weights_only=False)
        if st0["code"] != code_sha() or int(st0["step"]) != LATE_FROM:
            raise C8ps2Refused(f"T's state at 288: code {st0['code']}, step {st0['step']}")
        model.load_state_dict(st0["model"])
        opt.load_state_dict(st0["opt"])
        s0 = LATE_FROM
    else:
        model, opt, s0 = cc8._init_state("BKup", device, d)    # A0's 256 + B_K's moments, step-checked
        if s0 != FROM:
            raise C8ps2Refused(f"init at {s0}")
        if run == "T":
            t8.save_v(model, opt, d / "moments" / "step256.safetensors")
    if (d / "train_log.jsonl").exists():
        raise C8ps2Refused(f"{d}: a partial run exists; no resume in this unit (delete it by hand, say why)")
    meta = {"design": "trackC_writeup/design-C8ps2.md", "run": run, "code": code_sha(), "factor": FACTOR[run],
            "window": WINDOW[run], "from": s0, "until": UNTIL, "saves": list(SAVES[run]), "orig": str(ORIG[run]),
            "perm_sha256": hook["perm_sha256"], "n_micro": orig["n_micro"], "compile": orig["compile"],
            "amp": "bf16 autocast, float32 master", "tf32": False, "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "transformers": transformers.__version__}
    ct._jdump(d / "meta.json", meta)
    fwd = torch.compile(model) if orig["compile"] else model
    st = Stats([n for n, _ in model.named_parameters()])
    log = (d / "train_log.jsonl").open("a")
    losses, t0 = [], time.time()
    for s in range(s0 + 1, UNTIL + 1):
        x = torch.from_numpy(mt.batch_of(rows, perm, s - 1).astype(np.int64)).to(device, non_blocking=True)
        r = step_stats(fwd, model, opt, x, rate(run, s) * ct.PEAK, orig["n_micro"], st)
        if not math.isfinite(r["loss"]):
            tg.mark_refused(d, first_bad=s, reason="non-finite loss")
            raise tg.TrainRefused(f"{run} step {s}: loss {r['loss']}")
        r = {"step": s, **r, "wall_s": round(time.time() - t0, 2)}
        log.write(json.dumps(r) + "\n")  # json-writer: per-update JSONL log
        log.flush()
        losses.append(r["loss"])
        if s in SAVES[run]:
            ct.save_ckpt(model, d / "ckpt" / f"step{s}")
            t8.save_v(model, opt, d / "moments" / f"step{s}.safetensors")
        if run == "T" and s == LATE_FROM:
            tmp = d / "state288.tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": s, "code": code_sha()}, tmp)
            tmp.replace(d / "state288.pt")
        if s % 10 == 0 or s == UNTIL or s - s0 <= 2:
            print(json.dumps({"run": run, "step": s, "lr": r["lr"], "wall_s": r["wall_s"]}), flush=True)
    log.close()
    bad = nt.first_bad(losses, s0)
    if bad is not None:
        tg.mark_refused(d, first_bad=bad, reason="diverged")
        raise tg.TrainRefused(f"{run} diverged from update {bad}")
    tg.mark_done(d, UNTIL)
    print(json.dumps({"done": run, "wall_s": round(time.time() - t0)}), flush=True)
    return 0


# ---------------------------------------------------------------- λ at the saved states

def lam(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c8_sharp as sh
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "lam.jsonl"
    torch, device = ct._torch()
    x, xh = sh.held_batch(device)
    old = [json.loads(z) for z in f.read_text().splitlines() if z.strip()] if f.exists() else []
    if any(r["code"] != code_sha() or r["batch_sha256"] != xh or r.get("sharp") != sharp_sha() for r in old):
        raise C8ps2Refused(f"{f}: rows from other code or another batch; move it aside to recompute")
    done = {(r["run"], r["step"], r["what"]) for r in old}
    with f.open("a") as fh:
        for run, s in LAM_JOBS:
            d = run_dir(run)
            ck = ORIG["T"] / "ckpt" / f"step{FROM}" if s == FROM else d / "ckpt" / f"step{s}"
            if s != FROM:
                tg.check_readable(d, s)
            vf = d / "moments" / f"step{s}.safetensors"
            for what in ("raw", "pre"):
                if (run, s, what) in done:
                    continue
                m = cr.load_local(ck, device)
                for p in m.parameters():
                    p.requires_grad_(True)
                op, params = sh.hvp_fn(m, x)
                rec = {"run": run, "step": s, "what": what, "ckpt": str(ck), "batch_sha256": xh, "code": code_sha(),
                       "sharp": sharp_sha()}
                if what == "pre":
                    dd, k, masked = sh.precond_d(m, vf)
                    op = sh.precond_op(op, dd)
                    rec.update(v_file=str(vf), opt_step=k, masked_v0=masked)
                t0 = time.time()
                rec.update(sh.power(op, params), seconds=round(time.time() - t0, 1))
                fh.write(json.dumps(rec) + "\n")  # json-writer: per-state λ JSONL, read back by read
                fh.flush()
                print(json.dumps({k: rec[k] for k in ("run", "step", "what", "mu", "bottom_ritz", "iters",
                                                     "converged", "seconds")}), flush=True)
                del m, op, params
                torch.cuda.empty_cache()
    return 0


# ---------------------------------------------------------------- read

def checks() -> dict:
    from trackC_writeup import c8pop_twin as tw
    logs = {r: _orig_log(run_dir(r)) for r in FACTOR}
    origs = {r: _orig_log(p) for r, p in ORIG.items()}
    rerun = _orig_log(RERUN_TWIN)
    res = {}
    for r in FACTOR:
        lg = logs[r]
        want = list(range(START[r] + 1, UNTIL + 1))
        if sorted(lg) != want:
            raise C8ps2Refused(f"{r}: log covers {min(lg)}–{max(lg)}")
        res[f"lr_{r}"] = all(np.isclose(lg[s]["lr"], rate(r, s) * 1e-3, rtol=1e-9, atol=0) for s in want)
        res[f"gn_{r}"] = all(abs(lg[s]["g_norm"] - lg[s]["grad_norm"]) <= GN_RTOL * lg[s]["grad_norm"] for s in want)
    bar = float(np.mean([abs(rerun[s]["loss"] - origs["T"][s]["loss"]) for s in range(257, 289)]))
    res["loss257_T"] = abs(logs["T"][257]["loss"] - origs["T"][257]["loss"]) <= tw.LOSS0_TOL
    res["loss257_E"] = abs(logs["E"][257]["loss"] - origs["E"][257]["loss"]) <= tw.LOSS0_TOL
    gaps = {r: float(np.mean([abs(logs[r][s]["loss"] - origs[r][s]["loss"]) for s in range(START[r] + 1, 289 if r != "L" else 305)]))
            for r in FACTOR}
    res["gap_T"] = gaps["T"] <= GAP_X * bar
    res["gap_E"] = gaps["E"] <= GAP_X * bar
    return {"checks": res, "loss_gap": gaps, "bar_BK_3b_257_288": bar, "logs": logs}


def read(a) -> int:
    from core.records import write_record
    out = Path(a.out)
    c = checks()
    fl = out / "lam.jsonl"
    lam_rows = [json.loads(x) for x in fl.read_text().splitlines() if x.strip()]
    keys = [(r["run"], r["step"], r["what"]) for r in lam_rows]
    want = {(r, s, w) for r, s in LAM_JOBS for w in ("raw", "pre")}
    if len(set(keys)) != len(keys) or set(keys) != want:          # #472, CodeRabbit: every job, once
        raise C8ps2Refused(f"{fl}: duplicate or missing λ jobs")
    codes, batches = sorted({r["code"] for r in lam_rows}), sorted({r["batch_sha256"] for r in lam_rows})
    if len(codes) != 1 or batches != [HELD_BATCH]:
        raise C8ps2Refused(f"{fl}: rows from {len(codes)} codes or another batch")
    sharps = sorted({r.get("sharp") or "" for r in lam_rows})
    if not (codes[0] in LAM_CODES_APPROVED or (codes[0] == code_sha() and sharps == [sharp_sha()])):
        raise C8ps2Refused(f"{fl}: code {codes[0]} is neither approved nor this code with this c8_sharp.py")
    lam_input = {"sha256": hashlib.sha256(fl.read_bytes()).hexdigest()[:12], "code": codes[0], "batch": batches[0]}
    l256 = [r["mu"] for r in lam_rows if r["run"] == "T" and r["step"] == FROM and r["what"] == "raw"]
    c["checks"]["lam256"] = bool(l256) and abs(l256[0] - R_LAM256) <= LAM_RTOL * R_LAM256
    ok = all(c["checks"].values())
    res = read_rules(c["logs"], ok)
    from trackC_writeup import c8_sharp_rules as sr
    lam_tab = {f"{r['run']}{r['step']}_{r['what']}": {"mu": r["mu"], "bottom": r["bottom_ritz"], "iters": r["iters"],
                                                       "converged": r["converged"],
                                                       **({"c_star": sr.THRESH / r["mu"], "x_thresh": r["mu"] / sr.THRESH}
                                                          if r["what"] == "pre" else {})} for r in lam_rows}
    per_update = {r: {str(s): {k: v for k, v in row.items() if k != "step"} for s, row in lg.items()}
                  for r, lg in c["logs"].items()}
    body = {"design": "trackC_writeup/design-C8ps2.md", "code": code_sha(), "lam_input": lam_input,
            "checks": c["checks"], "pass": ok,
            "loss_gap": c["loss_gap"], "bar_BK_3b_257_288": c["bar_BK_3b_257_288"], **res, "lam": lam_tab,
            "beside": {"per_update": per_update}}
    write_record(out / "reading.json", body, require=(("stats",),),
                 allow_constant={"checks": "every check is True when it passes"})
    print(json.dumps({"pass": ok, "checks": c["checks"], "R_bounce": res["R_bounce"], "R_flip": res["R_flip"],
                      "c_g": {k: round(v, 4) for k, v in res["stats"]["c_g"].items()},
                      "f": {k: round(v, 4) for k, v in res["stats"]["f"].items()},
                      "lam": {k: [round(v["mu"], 1), round(v["bottom"], 1)] for k, v in lam_tab.items()}}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8ps2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("train")
    q.add_argument("--run", required=True, choices=tuple(FACTOR))
    for name in ("lam", "read"):
        sub.add_parser(name).add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"train": train, "lam": lam, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
