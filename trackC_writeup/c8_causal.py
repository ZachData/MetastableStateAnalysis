"""
trackC_writeup/c8_causal.py — C8 U3, candidate (iv) with (viii): the causal arms F_w and B_K↑, and B_O
continued to 1000 (`design-C8.md` "U3"; the rule and constants are `c8_causal_rules`, pushed before
any output; Blocked 184 (a), the user's).

C4's recipe is called unchanged (`c4_train.build`, `make_opt`, `step_once`, `save_ckpt`, `open_rows`,
`batch_of`; `c4pdf_train._load_a0_256`; `c4pdf_bk._moments`). Iteration i of a real update reads C4's
batch i, as every earlier arm did.

1. ``rows`` — the warm-up rows named and checked against every other use (``c8_causal_rules.check_rows``).
2. ``train --arm Fw`` — ``WARM_K`` updates at rate 0 on the warm-up rows (the weights must come out
   bit-equal to the init, and Adam's step at ``WARM_K``), then flat 1e-3 from C4's batch 0. Saves grid D
   ≤ ``--until`` and step 1 (H-w's beside row against C4's F).
   ``train --arm BKup --factor c`` — B_K with c · 1e-3 over updates 257-272, then 1e-3, to ``--until``.
   ``train --arm BO8`` — B_O's ``resume.pt`` at 512, at A0's rate, to 1000.
3. ``place`` — B_K↑'s c by secant on the drift at 272 only (trials of 16 updates, each its own
   directory); writes ``place.json``. The accepted trial is then continued by ``train --arm BKup``.
4. ``hcheck`` — H-w (F_w against F², F¹, F¹′) and H-up (B_K↑ against B_P, B_K, BK2); drifts only.
5. ``records`` — C4's records (`c4_read._records_of`, unchanged) on each arm's rule-T states.
6. ``read`` — rule T at each gated τ; refuses until H-w/H-up are on file and the user has registered or
   declined U3's entry (`c8_entries.json` key "iv", committed).

    python -m trackC_writeup.c8_causal train --arm Fw
    METS_DATA=<main>/data python -m trackC_writeup.c8_causal read --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c4_train as ct
from trackC_writeup import c4pdf_bk as bk
from trackC_writeup import c4pdf_rules as rl
from trackC_writeup import c4pdf_train as pt
from trackC_writeup import c8_causal_rules as cr8

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8/u3")
U2 = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8/u2")
ARMS = ("Fw", "BKup", "BO8")
ENTRIES = REPO / "trackC_writeup/c8_entries.json"
REGISTRY = REPO / "claims/registry.json"
BO_SRC = pt.ROOT / "BO"


class C8CausalRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8_causal.py").read_bytes()).hexdigest()[:12]


def codes() -> dict:
    return {"c8_causal": code_sha(), "c8_causal_rules": cr8.code_sha(), "c4_train": ct.code_sha(),
            "c4pdf_train": pt.code_sha(), "c4pdf_bk": bk.code_sha(), "c4pdf_rules": rl.code_sha()}


def arm_dir(root: Path, arm: str, factor: Optional[float] = None) -> Path:
    if arm == "BKup":
        if factor is None:
            raise C8CausalRefused("BKup needs --factor")
        return root / f"BKup_c{factor:.4f}"
    return root / arm


def save_steps(arm: str, until: int) -> tuple:
    if arm == "Fw":
        return tuple(sorted({1} | {s for s in rl.GRID_D if s <= until}))
    if arm == "BKup":
        return tuple(cr8.BRANCH_FROM + k for k in rl.OFFSETS if cr8.BRANCH_FROM + k <= until)
    if arm == "BO8":
        return tuple(s for s in rl.GRID_D if cr8.BO_FROM < s <= until)
    raise C8CausalRefused(f"arm {arm}")


def t_states(arm: str, until: int) -> List[int]:
    """The states rule T reads (Fw: grid D, so step 1 is not one; BO8: B_O's own to 512 first)."""
    if arm == "Fw":
        return [s for s in rl.GRID_D if s <= until]
    if arm == "BKup":
        return list(save_steps(arm, until))
    if arm == "BO8":
        return list(pt.save_steps("BO")) + list(save_steps(arm, until))
    raise C8CausalRefused(f"arm {arm}")


def ckpt_of(root: Path, arm: str, s: int, factor: Optional[float] = None) -> Path:
    if arm == "BO8" and s <= cr8.BO_FROM:
        return ct.ckpt_dir(pt.ROOT, "BO", s)
    d = arm_dir(root, arm, factor)
    return d / "ckpt" / f"step{s}"


def lr_of(arm: str, s: int, factor: Optional[float]) -> float:
    """The rate of the update that writes checkpoint ``s`` (iteration s − 1)."""
    if arm == "Fw":
        return ct.PEAK
    if arm == "BKup":
        return cr8.up_rate_factor(s, factor) * ct.PEAK
    if arm == "BO8":
        return ct.lr_pythia(s - 1)
    raise C8CausalRefused(f"arm {arm}")


def rows_cmd(a) -> int:
    rows = ct.open_rows(ct.ROOT)
    out = cr8.check_rows(rows.shape[0])
    lo, hi = cr8.WARM_ROWS
    w = np.asarray(rows[lo:hi])
    out.update({"max_token": int(w.max()), "vocab": 50304, "distinct_tokens": int(len(np.unique(w))),
                "sha256": hashlib.sha256(w.tobytes()).hexdigest(), "code": codes()})
    out["pass"] = bool(out["pass"] and out["max_token"] < 50304)
    ct._jdump(Path(a.out) / "rows.json", out)
    print(json.dumps({k: out[k] for k in ("warm_rows", "pass", "max_token", "distinct_tokens")}))
    return 0 if out["pass"] else 1


def _init_state(arm, device, d: Path):
    """Model and optimiser at the arm's start, before any real update."""
    import torch
    model = ct.build(device) if arm == "Fw" else pt._load_a0_256(device)
    opt = ct.make_opt(model)
    if arm == "BKup":
        opt.load_state_dict(bk._moments(device))
        if bk._opt_step(opt) != {cr8.BRANCH_FROM}:
            raise C8CausalRefused(f"loaded optimiser at steps {bk._opt_step(opt)}")
        return model, opt, cr8.BRANCH_FROM
    if arm == "BO8":
        st = torch.load(BO_SRC / "resume.pt", map_location=device, weights_only=False)
        if int(st["step"]) != cr8.BO_FROM:
            raise C8CausalRefused(f"B_O's resume.pt at {st['step']}")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        if bk._opt_step(opt) != {cr8.BO_FROM - cr8.BRANCH_FROM}:
            raise C8CausalRefused(f"B_O's optimiser at steps {bk._opt_step(opt)}")
        sd = pt._sd(ct.ckpt_dir(pt.ROOT, "BO", cr8.BO_FROM))
        bad = [k for k, v in model.state_dict().items() if k in sd and not np.array_equal(v.detach().cpu().numpy(), sd[k])]
        if bad:
            raise C8CausalRefused(f"B_O's resume.pt differs from its step-512 file on {bad[:3]}")
        return model, opt, cr8.BO_FROM
    return model, opt, 0


def _warm(model, opt, fwd, rows, n_micro: int, log) -> dict:
    """F_w's warm-up: WARM_K updates at rate 0 on the warm-up rows."""
    import torch
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    lo, _ = cr8.WARM_ROWS
    for j in range(cr8.WARM_K):
        x = torch.from_numpy(np.asarray(rows[lo + j * ct.BATCH: lo + (j + 1) * ct.BATCH]).astype(np.int64)).to(
            before[next(iter(before))].device, non_blocking=True)
        r = ct.step_once(fwd, opt, x, 0.0, n_micro)
        log.write(json.dumps({"warm": j + 1, **r}) + "\n")
        log.flush()
    moved = [k for k, v in model.state_dict().items() if not torch.equal(v, before[k])]
    steps = bk._opt_step(opt)
    if moved or steps != {cr8.WARM_K}:
        raise C8CausalRefused(f"warm-up moved {moved[:3]} or optimiser at {steps}")
    return {"warm_k": cr8.WARM_K, "weights_bit_equal_to_init": True, "opt_step": cr8.WARM_K}


def train(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    arm, root = a.arm, Path(a.root)
    factor = a.factor if arm == "BKup" else None
    until = a.until or {"Fw": cr8.FW_UNTIL, "BKup": cr8.UP_UNTIL, "BO8": cr8.BO_UNTIL}[arm]
    torch, device = ct._torch()
    import transformers
    d = arm_dir(root, arm, factor)
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    rows = ct.open_rows(ct.ROOT)
    model, opt, s0 = _init_state(arm, device, d)
    saves = save_steps(arm, max(until, cr8.FW_D5_UNTIL if arm == "Fw" else until))
    cs = codes()
    state, start = d / "resume.pt", s0
    if state.exists():
        r0 = torch.load(state, map_location=device, weights_only=False)
        if r0["code"] != cs and not a.allow_code_change:
            raise C8CausalRefused(f"resume state from code {r0['code']}, now {cs}")
        model.load_state_dict(r0["model"])
        opt.load_state_dict(r0["opt"])
        start = int(r0["step"])
    if until <= start:
        print(json.dumps({"arm": arm, "resume_step": start, "nothing_to_train": True}))
        return 0
    meta_p = d / "meta.json"
    if meta_p.exists():
        m0 = json.loads(meta_p.read_text())
        if m0["n_micro"] != a.n_micro or m0["compile"] != a.compile or m0.get("factor") != factor:
            raise C8CausalRefused(f"{arm} began with n_micro {m0['n_micro']}, compile {m0['compile']}, "
                                  f"factor {m0.get('factor')}")
    else:
        ct._jdump(meta_p, {"design": "trackC_writeup/design-C8.md U3", "arm": arm, "code": cs, "factor": factor,
                           "n_micro": a.n_micro, "compile": a.compile, "attn": "sdpa",
                           "amp": "bf16 autocast, float32 master", "tf32": False,
                           "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                           "transformers": transformers.__version__,
                           "init": {"Fw": [ct.BASE, ct.INIT_REV, f"moments warmed {cr8.WARM_K} updates at rate 0 on rows "
                                           f"{list(cr8.WARM_ROWS)}"],
                                    "BKup": ["A0", cr8.BRANCH_FROM, "moments from " + str(bk.REBUILD / "A0/resume.pt")],
                                    "BO8": [str(BO_SRC / "resume.pt"), cr8.BO_FROM]}[arm],
                           "rate": {"Fw": "peak flat", "BKup": f"{factor} x peak for 257-{cr8.UP_AT}, then peak",
                                    "BO8": "lr_pythia"}[arm], "saves": list(saves)})
    fwd = torch.compile(model) if a.compile else model
    log = (d / "train_log.jsonl").open("a")
    log.write(json.dumps({"segment": {"from": start, "until": until, "code": cs,
                                      "started": time.strftime("%Y-%m-%dT%H:%M:%S")}}) + "\n")
    if start == s0:
        if arm == "Fw":
            w = _warm(model, opt, fwd, rows, a.n_micro, log)
            ct._jdump(d / "warm.json", {**w, "rows": list(cr8.WARM_ROWS), "code": cs})
        if arm != "BO8" and not (d / "ckpt" / f"step{s0}").exists():
            ct.save_ckpt(model, d / "ckpt" / f"step{s0}")
    t0, last, losses = time.time(), start, []

    def save_state(s):
        tmp = state.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": s, "code": cs}, tmp)
        tmp.replace(state)
    for s in range(start + 1, until + 1):
        x = torch.from_numpy(ct.batch_of(rows, s - 1).astype(np.int64)).to(device, non_blocking=True)
        r = ct.step_once(fwd, opt, x, lr_of(arm, s, factor), a.n_micro)
        if not math.isfinite(r["loss"]):
            raise C8CausalRefused(f"{arm} step {s}: loss {r['loss']}")
        r = {"step": s, **r, "wall_s": round(time.time() - t0, 2)}
        log.write(json.dumps(r) + "\n")
        log.flush()
        losses.append(r["loss"])
        if s in saves:
            ct.save_ckpt(model, d / "ckpt" / f"step{s}")
        if s in saves or s - last >= a.resume_every or s == until:
            save_state(s)
            last = s
        if s % pt.DIVERGE_EVERY == 0 or s == until:
            dv = ct.diverged(losses)
            if dv is not None:
                save_state(s)
                log.close()
                raise C8CausalRefused(f"{arm} diverged at update {dv} of this segment: stopped at {s}")
        if s % 10 == 0 or s == until or s - s0 <= 2:
            print(json.dumps({"arm": arm, "step": s, "lr": r["lr"]}), flush=True)   # no loss printed (unread)
    log.close()
    print(json.dumps({"done": arm, "factor": factor, "until": until, "wall_s": round(time.time() - t0)}), flush=True)
    return 0


# ---------------------------------------------------------------- drifts (H-w, H-up, place)

def _rel(x: Dict[str, np.ndarray], y: Dict[str, np.ndarray]) -> float:
    num = sum(float(np.sum((x[k].astype(np.float64) - y[k].astype(np.float64)) ** 2)) for k in y)
    return float(np.sqrt(num / sum(float(np.sum(y[k].astype(np.float64) ** 2)) for k in y)))


def drift(ck: Path, ref: Path) -> float:
    return _rel(pt._sd(ck), pt._sd(ref))


def _a0_256() -> Path:
    return ct.ckpt_dir(pt.C4_ROOT, "A0", cr8.BRANCH_FROM)


def place(a) -> int:
    """B_K↑'s c: trials of 16 updates; the drift at 272 from A0's 256 file is all that is read."""
    import subprocess
    import sys
    root, out = Path(a.root), Path(a.out)
    d_bp = drift(ct.ckpt_dir(pt.ROOT, "BP", cr8.UP_AT), _a0_256())
    d_bk = drift(ct.ckpt_dir(pt.ROOT, "BK", cr8.UP_AT), _a0_256())
    tol = cr8.up_tol(d_bp, d_bk)
    p = out / "place.json"
    rec = json.loads(p.read_text()) if p.exists() else {"code": codes(), "bp": d_bp, "bk": d_bk, "tol": tol,
                                                        "trials": [[1.0, d_bk]], "accepted": None}
    while rec["accepted"] is None:
        n = len(rec["trials"]) - 1
        if n >= cr8.MAX_TRIALS:
            rec["refused"] = f"no c within {tol:.4g} of B_P's drift in {n} trials"
            ct._jdump(p, rec)
            raise C8CausalRefused(rec["refused"])
        c = cr8.first_guess(d_bp, d_bk) if n == 0 else cr8.next_c([tuple(t) for t in rec["trials"]], d_bp)
        c = round(c, 4)
        cmd = [sys.executable, "-m", "trackC_writeup.c8_causal", "train", "--arm", "BKup", "--factor", f"{c}",
               "--until", str(cr8.UP_AT), "--root", str(root), "--n-micro", str(a.n_micro)]
        if not a.compile:
            cmd.append("--no-compile")
        subprocess.run(cmd, check=True)
        dc = drift(ckpt_of(root, "BKup", cr8.UP_AT, c), _a0_256())
        rec["trials"].append([c, dc])
        print(json.dumps({"trial": n + 1, "c": c, "drift_272": round(dc, 6), "target": round(d_bp, 6),
                          "tol": round(tol, 6)}), flush=True)
        if abs(dc - d_bp) <= tol:
            rec["accepted"] = c
        ct._jdump(p, rec)
    print(json.dumps({"accepted": rec["accepted"]}))
    return 0


def hcheck(a) -> int:
    root, out = Path(a.root), Path(a.out)
    res: Dict[str, dict] = {"code": codes()}
    if a.fw:
        i_fw = arm_dir(root, "Fw") / "ckpt" / "step0"
        sts = cr8.HW_STEPS + cr8.HW_BESIDE
        d = {"Fw": {s: drift(arm_dir(root, "Fw") / "ckpt" / f"step{s}", i_fw) for s in sts}}
        for name, r_, arm in (("F2", U2, "F2"), ("F1", pt.ROOT, "F1"), ("F1r", pt.ROOT / "rep2", "F1")):
            i0 = ct.ckpt_dir(r_, arm, 0)
            d[name] = {s: drift(ct.ckpt_dir(r_, arm, s), i0) for s in sts}
        res["H-w"] = cr8.hw(d["Fw"], d["F2"], d["F1"], d["F1r"])
        res["H-w"]["beside_s1"] = {"Fw": drift(arm_dir(root, "Fw") / "ckpt" / "step1", i_fw),
                                   "F_c4": drift(ct.ckpt_dir(ct.ROOT, "F", 1), ct.ckpt_dir(ct.ROOT, "F", 0))}
        res["H-w"]["init_bit_equal_to_F2_init"] = bool(all(
            np.array_equal(v, w) for v, w in zip(pt._sd(i_fw).values(), pt._sd(ct.ckpt_dir(U2, "F2", 0)).values())))
    if a.factor is not None:
        sts = cr8.UP_SAME + (cr8.UP_AT,)
        a0 = _a0_256()
        d = {"up": {s: drift(ckpt_of(root, "BKup", s, a.factor), a0) for s in sts},
             "bp": {s: drift(ct.ckpt_dir(pt.ROOT, "BP", s), a0) for s in sts},
             "bk": {s: drift(ct.ckpt_dir(pt.ROOT, "BK", s), a0) for s in sts},
             "bk2": {s: drift(ct.ckpt_dir(U2, "BK2", s), a0) for s in sts}}
        res["H-up"] = {"factor": a.factor, **cr8.hup(d["up"], d["bp"], d["bk"], d["bk2"])}
    p = out / "hcheck.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(res)
    ct._jdump(p, old)
    print(json.dumps({k: v.get("pass") for k, v in res.items() if isinstance(v, dict) and "pass" in v}))
    return 0


# ---------------------------------------------------------------- records and read

def records(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackA_force.a1a import V1
    from trackC_writeup import c4_read as cr
    from transformers import AutoTokenizer
    torch, device = cr.c._torch_setup()
    out, root = Path(a.out), Path(a.root)
    tok = AutoTokenizer.from_pretrained(cr.TOKENIZER[0], revision=cr.TOKENIZER[1])
    arm, until = a.arm, a.until or {"Fw": cr8.FW_UNTIL, "BKup": cr8.UP_UNTIL, "BO8": cr8.BO_UNTIL}[a.arm]
    first = True
    for s in t_states(arm, until):
        if all(cr.rec_path(out, arm, s, p).exists() for p in V1):
            continue
        d = ckpt_of(root, arm, s, a.factor)
        if not d.exists():
            raise C8CausalRefused(f"{d}: missing")
        model = cr.load_local(d, device)
        cr._records_of(model, tok, device, out, arm, s, str(d))
        if first:
            r = json.loads(cr.rec_path(out, arm, s, V1[0]).read_text())
            print(f"first record populated: {arm} step {s}, n {r['n']}", flush=True)
            first = False
        del model
        torch.cuda.empty_cache()
    print(json.dumps({"arm": arm, "records": len(t_states(arm, until))}), flush=True)
    return 0


def registration(entries: Path = ENTRIES, registry: Path = REGISTRY, check_git: bool = True) -> str:
    if not entries.exists():
        return "pending"
    if check_git and not pt.committed(entries):
        raise C8CausalRefused(f"{entries}: counts only when committed (tracked and clean)")
    v = json.loads(entries.read_text()).get("iv")
    ids = {p.get("id") for p in json.loads(registry.read_text()).get("predictions", [])}
    return "declined" if v == "declined" else f"registered as {v}" if v in ids else "pending"


def read(a) -> int:
    from trackC_writeup import c4pdf_read as pr
    from trackC_writeup import c8_read as c8r
    out = Path(a.out)
    reg = registration()
    if reg == "pending":
        raise C8CausalRefused("U3's entry neither registered nor declined (D4 (a)): no rule T is read")
    hc = json.loads((out / "hcheck.json").read_text())
    if "H-w" not in hc or "H-up" not in hc:
        raise C8CausalRefused("H-w and H-up must be on file before rule T is read")
    acc = json.loads((out / "place.json").read_text())["accepted"]
    if acc is None or hc["H-up"]["factor"] != acc:
        raise C8CausalRefused(f"H-up read at factor {hc['H-up']['factor']}, place.json accepted {acc}")
    rdir = out / "records_root"
    arms_tau = pr.gated_arms()
    until_fw = a.fw_until
    res = {"rules": {"c8_causal_rules": cr8.code_sha(), "c4pdf_rules": rl.code_sha()}, "code": codes(),
           "registration": reg, "gated": list(arms_tau), "inputs": {"hcheck_sha256": hashlib.sha256(
               (out / "hcheck.json").read_bytes()).hexdigest()}, "checks": {"H-w": hc["H-w"]["pass"], "H-up": hc["H-up"]["pass"]},
           "per_tau": {k: {} for k in arms_tau}}
    trs: Dict[str, Dict[str, dict]] = {}
    for arm, until in (("Fw", until_fw), ("BKup", cr8.UP_UNTIL), ("BO8", cr8.BO_UNTIL)):
        st = t_states(arm, until)
        recs = pr.load_recs(rdir, arm, st)
        res["inputs"][f"{arm}_records"] = {"dir": str(rdir / arm), "states": [st[0], st[-1], len(st)],
                                           "sha256": c8r._records_sha(rdir, arm, st)}
        mats = pr.mats_of(recs, st, arms_tau)
        trs[arm] = {k: rl.transient(mats[k], st) for k in arms_tau}
    for k in arms_tau:
        fw = trs["Fw"][k]["present"] if hc["H-w"]["pass"] else None
        up = trs["BKup"][k]["present"] if hc["H-up"]["pass"] else None
        res["per_tau"][k] = {"Fw": trs["Fw"][k], "BKup": trs["BKup"][k], "BO8": trs["BO8"][k],
                             "joint": cr8.joint(fw, up), "viii": cr8.viii_label(trs["BO8"][k])}
    res["R_iv"] = cr8.r_iv({k: trs["BKup"][k]["present"] for k in arms_tau}, hc["H-up"]["pass"])
    res["D5_runs"] = cr8.d5_runs(hc["H-w"]["pass"], {k: trs["Fw"][k]["present"] for k in arms_tau}) \
        if until_fw == cr8.FW_UNTIL else None
    ct._jdump(out / f"reading_fw{until_fw}.json", res)
    print(json.dumps({"R_iv": res["R_iv"], "D5_runs": res["D5_runs"],
                      **{k: {"joint": v["joint"], "viii": v["viii"]} for k, v in res["per_tau"].items()}}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="c8_causal")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("rows")
    q.add_argument("--out", required=True)
    for name in ("train", "place"):
        q = sub.add_parser(name)
        q.add_argument("--root", default=str(ROOT))
        q.add_argument("--n-micro", type=int, default=512)
        q.add_argument("--no-compile", dest="compile", action="store_false")
        if name == "train":
            q.add_argument("--arm", required=True, choices=ARMS)
            q.add_argument("--factor", type=float)
            q.add_argument("--until", type=int)
            q.add_argument("--resume-every", type=int, default=25)
            q.add_argument("--allow-code-change", action="store_true")
        else:
            q.add_argument("--out", required=True)
    q = sub.add_parser("hcheck")
    q.add_argument("--root", default=str(ROOT))
    q.add_argument("--out", required=True)
    q.add_argument("--fw", action="store_true")
    q.add_argument("--factor", type=float)
    q = sub.add_parser("records")
    q.add_argument("--root", default=str(ROOT))
    q.add_argument("--out", required=True, help="the records root (<u3 dir>/records_root)")
    q.add_argument("--arm", required=True, choices=ARMS)
    q.add_argument("--factor", type=float)
    q.add_argument("--until", type=int)
    q = sub.add_parser("read")
    q.add_argument("--out", required=True)
    q.add_argument("--fw-until", type=int, default=cr8.FW_UNTIL)
    a = p.parse_args(argv)
    return {"rows": rows_cmd, "train": train, "place": place, "hcheck": hcheck, "records": records,
            "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
