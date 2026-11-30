"""
trackC_writeup/c8pj.py — C8′ (j) (ROADMAP §8 C8′ (j)): BKX, an early overshoot matched to BKL's step on
the ratio scale (no larger than BKL's on any of three scales), saved on the finer grid
(`design-C8pj.md`; the rules and constants are `c8pj_rules`, pushed before any output).

C4's recipe and U3's state loader are called unchanged, as in `c8ph` (`c4_train.make_opt`,
`step_once`, `save_ckpt`, `batch_of`; `c8_causal._init_state("BKup", ...)`, `drift`;
`c4_read._records_of`, `load_local`). `c8ph`'s input checks are reused (`check_inputs`,
`check_target`); `c8ph.py` itself is not edited, since its hash is in (h)'s records. Iteration i of a
real update reads C4's batch i, as B_K↑ and BKM. The harness list's holes stay closed as in `c8ph`:
roots resolved, cached records source-checked whenever they exist, an orphaned checkpoint removed on
resume, an empty gate refusing, every input fingerprinted in ``reading.json``.

1. ``place`` — c_X by trials of 16 updates (``train --factor c --until 272``).
2. ``train`` (c_X from ``place.json``) to 384.
3. ``hcheck`` — H-size_X (drift only; D1 (b)'s inputs recomputed from the checkpoints).
4. ``records`` — C4's records on ``F_STATES`` (which hold ``T_STATES``).
5. ``read`` — R_scale, R_grid, R_j (tier 1).

    python -m trackC_writeup.c8pj place --out <dir>
    METS_DATA=<main>/data python -m trackC_writeup.c8pj read --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from trackA_force.a1a import DATA, REPO, V1
from trackC_writeup import c4_train as ct
from trackC_writeup import c4pdf_rules as rl
from trackC_writeup import c4pdf_train as pt
from trackC_writeup import c8_causal as cc8
from trackC_writeup import c8p
from trackC_writeup import c8ph
from trackC_writeup import c8ph_rules as rh
from trackC_writeup import c8pj_rules as rj

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/j")
H_PLACE = DATA / "trackC/c8p/2026-11-30-h/place.json"
ARM = "BKX"


class C8pjRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pj.py").read_bytes()).hexdigest()[:12]


def codes() -> dict:
    return {"c8pj": code_sha(), "c8pj_rules": rj.code_sha(), "c8ph": c8ph.code_sha(), "c8ph_rules": rh.code_sha(),
            "c8p": c8p.code_sha(), "c8_causal": cc8.code_sha(), "c4_train": ct.code_sha(),
            "c4pdf_rules": rl.code_sha()}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_inputs() -> None:
    """(h)'s checks, then (h)'s place.json is the file the rules copied c_M and BKM's drift from."""
    c8ph.check_inputs()
    if _sha(H_PLACE)[:12] != rj.H_PLACE:
        raise C8pjRefused(f"{H_PLACE}: sha256 {_sha(H_PLACE)[:12]}, the rules copied from {rj.H_PLACE}")
    pl = json.loads(H_PLACE.read_text())
    if pl["accepted"] != rj.C_M or [tuple(t) for t in pl["trials"]] != [(rj.C_M, rj.INC_M)]:
        raise C8pjRefused("the rules' C_M / INC_M differ from (h)'s place.json")


def check_target() -> dict:
    """TARGET_X's inputs, recomputed: (h)'s three (c8ph.check_target) and B_K's two steps."""
    got = c8ph.check_target()
    k = {s: pt._sd(ct.ckpt_dir(pt.ROOT, "BK", s)) for s in (256, 272, 288, 304)}

    def dist(a, b):
        return c8ph._norm({n: a[n].astype(np.float64) - b[n].astype(np.float64) for n in a})
    got.update({"STEP_K_EARLY": dist(k[272], k[256]), "STEP_K_LATE": dist(k[304], k[288]),
                "BK_256_is_A0": dist(k[256], pt._sd(cc8._a0_256()))})
    bad = {n: got[n] for n in ("STEP_K_EARLY", "STEP_K_LATE") if abs(got[n] - getattr(rj, n)) > 1e-9 * getattr(rj, n)}
    if bad or got["BK_256_is_A0"] != 0.0:
        raise C8pjRefused(f"TARGET_X's inputs differ from the checkpoints: {bad}, B_K 256 vs A0 {got['BK_256_is_A0']}")
    return got


def arm_dir(root: Path, c: float) -> Path:
    return root.resolve() / f"{ARM}_c{c:.4f}"


def ckpt(root: Path, c: float, s: int) -> Path:
    return arm_dir(root, c) / "ckpt" / f"step{s}"


def accepted_c(out: Path) -> float:
    rec = json.loads((out / "place.json").read_text())
    if rec.get("accepted") is None:
        raise C8pjRefused(f"{out / 'place.json'}: no accepted c")
    return float(rec["accepted"])


# ---------------------------------------------------------------- train

def train(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    check_inputs()
    root = Path(a.root).resolve()
    out = Path(a.out).resolve() if a.out else None
    if a.factor is not None:
        c = a.factor
    elif out is not None:
        c = accepted_c(out)
    else:
        raise C8pjRefused("BKX needs --factor or --out with an accepted place.json")
    upto = a.until or rj.UNTIL
    if upto > rj.UP_AT and (out is None or accepted_c(out) != c):
        raise C8pjRefused(f"BKX past {rj.UP_AT} only at place.json's accepted c")
    torch, device = ct._torch()
    import transformers
    d = arm_dir(root, c)
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    rows = ct.open_rows(ct.ROOT)
    model, opt, s0 = cc8._init_state("BKup", device, d)        # A0's 256 + rebuilt moments, step-checked
    saves = rj.saves(ARM)
    cs = codes()
    state, start = d / "resume.pt", s0
    if state.exists():
        r0 = torch.load(state, map_location=device, weights_only=False)
        if r0["code"] != cs:
            raise C8pjRefused(f"resume state from code {r0['code']}, now {cs}")
        model.load_state_dict(r0["model"])
        opt.load_state_dict(r0["opt"])
        start = int(r0["step"])
    if upto <= start:
        print(json.dumps({"arm": ARM, "c": c, "resume_step": start, "nothing_to_train": True}))
        return 0
    meta_p = d / "meta.json"
    if meta_p.exists():
        m0 = json.loads(meta_p.read_text())
        if m0["n_micro"] != a.n_micro or m0["compile"] != a.compile or m0["factor"] != c:
            raise C8pjRefused(f"BKX began with n_micro {m0['n_micro']}, compile {m0['compile']}, c {m0['factor']}")
    else:
        ct._jdump(meta_p, {"design": "trackC_writeup/design-C8pj.md", "arm": ARM, "code": cs, "factor": c,
                           "n_micro": a.n_micro, "compile": a.compile, "attn": "sdpa",
                           "amp": "bf16 autocast, float32 master", "tf32": False,
                           "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                           "transformers": transformers.__version__,
                           "init": ["A0", rj.BRANCH_FROM, "moments as B_K (c4pdf_bk._moments)"],
                           "rate": f"{c} x peak for {rj.BRANCH_FROM + 1}-{rj.UP_AT}, then peak",
                           "saves": list(saves)})
    fwd = torch.compile(model) if a.compile else model
    log = (d / "train_log.jsonl").open("a")
    log.write(json.dumps({"segment": {"from": start, "until": upto, "code": cs,
                                      "started": time.strftime("%Y-%m-%dT%H:%M:%S")}}) + "\n")
    c8p._drop_orphans(d, start, saves, log)
    if start == s0 and not (d / "ckpt" / f"step{s0}").exists():
        ct.save_ckpt(model, d / "ckpt" / f"step{s0}")
    t0, last, losses = time.time(), start, []

    def save_state(s):
        tmp = state.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": s, "code": cs}, tmp)
        tmp.replace(state)
    for s in range(start + 1, upto + 1):
        x = torch.from_numpy(ct.batch_of(rows, s - 1).astype(np.int64)).to(device, non_blocking=True)
        r = ct.step_once(fwd, opt, x, rj.rate_factor(s, c) * ct.PEAK, a.n_micro)
        if not math.isfinite(r["loss"]):
            raise C8pjRefused(f"BKX step {s}: loss {r['loss']}")
        r = {"step": s, **r, "wall_s": round(time.time() - t0, 2)}
        log.write(json.dumps(r) + "\n")
        log.flush()
        losses.append(r["loss"])
        if s in saves:
            ct.save_ckpt(model, d / "ckpt" / f"step{s}")
        if s in saves or s - last >= a.resume_every or s == upto:
            save_state(s)
            last = s
        if s % pt.DIVERGE_EVERY == 0 or s == upto:
            dv = ct.diverged(losses)
            if dv is not None:
                save_state(s)
                log.close()
                raise C8pjRefused(f"BKX diverged at update {dv} of this segment: stopped at {s}")
        if s % 10 == 0 or s == upto or s - s0 <= 2:
            print(json.dumps({"arm": ARM, "step": s, "lr": r["lr"]}), flush=True)   # no loss printed (unread)
    log.close()
    print(json.dumps({"done": ARM, "c": c, "until": upto, "wall_s": round(time.time() - t0)}), flush=True)
    return 0


# ---------------------------------------------------------------- place (drift at 272 only)

def place(a) -> int:
    check_inputs()
    tgt = check_target()
    root, out = Path(a.root).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    a0 = cc8._a0_256()
    p = out / "place.json"
    rec = json.loads(p.read_text()) if p.exists() else {"code": codes(), "target": rj.TARGET_X, "tol": rj.TOL_X,
                                                        "target_inputs": tgt, "trials": [], "accepted": None}
    if rec["code"] != codes():
        raise C8pjRefused(f"{p}: written by code {rec['code']}")
    while rec["accepted"] is None:
        n = len(rec["trials"])
        if n >= rj.MAX_TRIALS:
            rec["refused"] = f"no c within {rj.TOL_X:.4g} of {rj.TARGET_X:.6f} in {n} trials"
            ct._jdump(p, rec)
            raise C8pjRefused(rec["refused"])
        c = round(rj.next_c([tuple(t) for t in rec["trials"]]), 4)
        cmd = [sys.executable, "-m", "trackC_writeup.c8pj", "train", "--factor", f"{c}", "--until", str(rj.UP_AT),
               "--root", str(root), "--n-micro", str(a.n_micro)]
        if not a.compile:
            cmd.append("--no-compile")
        subprocess.run(cmd, check=True)
        dc = cc8.drift(ckpt(root, c, rj.UP_AT), a0)
        rec["trials"].append([c, dc])
        print(json.dumps({"trial": n + 1, "c": c, "drift_272": round(dc, 6), "target": round(rj.TARGET_X, 6),
                          "tol": round(rj.TOL_X, 6)}), flush=True)
        if rj.accepted(dc):
            rec["accepted"] = c
            rec["root"] = str(arm_dir(root, c))
        ct._jdump(p, rec)
    print(json.dumps({"accepted": rec["accepted"]}))
    return 0


# ---------------------------------------------------------------- H-size_X

def hcheck(a) -> int:
    check_inputs()
    check_target()
    root, out = Path(a.root).resolve(), Path(a.out).resolve()
    c = accepted_c(out)
    inc_x = cc8.drift(ckpt(root, c, rj.UP_AT), cc8._a0_256())
    rec = {"code": codes(), "c_X": c, "bkx_dir": str(arm_dir(root, c)), "H-size_X": rj.h_size(inc_x)}
    ct._jdump(out / "hcheck.json", rec)
    print(json.dumps({"H-size_X": rec["H-size_X"]["pass"], "inc_X": inc_x}))
    return 0


# ---------------------------------------------------------------- records (F_STATES)

def records(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c4_read as cr
    from transformers import AutoTokenizer
    root, out = Path(a.root).resolve(), Path(a.out).resolve()
    rdir = out / "records_root"
    c = accepted_c(out)
    torch, device = cr.c._torch_setup()
    tok = AutoTokenizer.from_pretrained(cr.TOKENIZER[0], revision=cr.TOKENIZER[1])
    first = True
    for s in rj.F_STATES:
        d = ckpt(root, c, s)
        have = [f for f in (cr.rec_path(rdir, ARM, s, p) for p in V1) if f.exists()]
        bad = [str(f) for f in have if not c8p._source_ok(f, d)]
        if bad:
            raise C8pjRefused(f"cached records from another source: {bad[:2]}")
        if len(have) == len(V1):
            continue
        if not d.exists():
            raise C8pjRefused(f"{d}: missing")
        model = cr.load_local(d, device)
        cr._records_of(model, tok, device, rdir, ARM, s, str(d))
        if first:
            r = json.loads(cr.rec_path(rdir, ARM, s, V1[0]).read_text())
            print(f"first record populated: {ARM} step {s}, n {r['n']}", flush=True)
            first = False
        del model
        torch.cuda.empty_cache()
    print(json.dumps({"arm": ARM, "records": len(rj.F_STATES)}), flush=True)
    return 0


# ---------------------------------------------------------------- read

def read(a) -> int:
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c4pdf_read as pr
    from trackC_writeup import c8_read as c8r
    root, out = Path(a.root).resolve(), Path(a.out).resolve()
    hc = json.loads((out / "hcheck.json").read_text())
    c = accepted_c(out)
    if hc["c_X"] != c or hc["bkx_dir"] != str(arm_dir(root, c)) or hc["code"] != codes():
        raise C8pjRefused("hcheck.json measured another BKX, or under other code")
    rdir = out / "records_root"
    fs = list(rj.F_STATES)
    bad = [(s, p) for s in fs for p in V1 if not c8p._source_ok(cr.rec_path(rdir, ARM, s, p), ckpt(root, c, s))]
    if bad:
        raise C8pjRefused(f"records not from {arm_dir(root, c)}: {bad[:3]}")
    arms_tau = pr.gated_arms()
    recs = pr.load_recs(rdir, ARM, fs)
    per = {}
    for grid, st in (("T", list(rj.T_STATES)), ("F", fs)):
        mats = pr.mats_of(recs, st, arms_tau)
        per[grid] = {k: {**rl.transient(mats[k], st), "beside": rj.run_counts(mats[k], st)} for k in arms_tau}
    scale = rj.r_scale({k: per["T"][k]["present"] for k in arms_tau},
                       {k: per["T"][k].get("onset") for k in arms_tau}, hc["H-size_X"]["pass"])
    cmp = {k: rj.compare(per["T"][k], per["F"][k]) for k in arms_tau}
    grid = rj.r_grid(cmp, {k: per["F"][k].get("onset") for k in arms_tau})
    res = {"rules": {"c8pj_rules": rj.code_sha(), "c4pdf_rules": rl.code_sha()}, "code": codes(), "tier": 1,
           "gated": list(arms_tau), "c_X": c, "H-size_X": hc["H-size_X"],
           "inputs": {"hcheck_sha256": _sha(out / "hcheck.json"), "place_sha256": _sha(out / "place.json"),
                      "h_place_sha256": _sha(H_PLACE),
                      "records": {"dir": str(rdir / ARM), "states": [fs[0], fs[-1], len(fs)],
                                  "sha256": c8r._records_sha(rdir, ARM, fs)}},
           "per_tau_T": per["T"], "per_tau_F": per["F"], "per_tau_compare": cmp, "R_scale": scale, "R_grid": grid,
           "R_j": rj.r_j(scale, grid)}
    ct._jdump(out / "reading.json", res)
    print(json.dumps({"R_scale": scale, "R_grid": grid, "R_j": res["R_j"],
                      **{f"{g}:{k}": (v["present"], v.get("onset"), v.get("end"), v["beside"]["margin"])
                         for g in per for k, v in per[g].items()}}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="c8pj")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("train")
    q.add_argument("--factor", type=float)
    q.add_argument("--out", help="the (j) data dir holding place.json (past 272)")
    q.add_argument("--root", default=str(ROOT))
    q.add_argument("--n-micro", type=int, default=512)
    q.add_argument("--no-compile", dest="compile", action="store_false")
    q.add_argument("--until", type=int)
    q.add_argument("--resume-every", type=int, default=25)
    q = sub.add_parser("place")
    q.add_argument("--out", required=True)
    q.add_argument("--root", default=str(ROOT))
    q.add_argument("--n-micro", type=int, default=512)
    q.add_argument("--no-compile", dest="compile", action="store_false")
    for name in ("hcheck", "records", "read"):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
        q.add_argument("--root", default=str(ROOT))
    a = p.parse_args(argv)
    return {"train": train, "place": place, "hcheck": hcheck, "records": records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
