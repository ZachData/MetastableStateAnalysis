"""
trackC_writeup/c8ph.py — C8′ (h) (ROADMAP §8 C8′ (h)): BKM, the size-matched early overshoot, and BKD,
B_K↑ re-run with a save at every update over 257–272 (`design-C8ph.md`; the rules and constants are
`c8ph_rules`, pushed before any output).

C4's recipe and U3's state loader are called unchanged (`c4_train.make_opt`, `step_once`, `save_ckpt`,
`batch_of`; `c8_causal._init_state("BKup", ...)`, `drift`; `c4_read._records_of`, `load_local`;
`c8_stats.measure_state`, `load_tables`). Iteration i of a real update reads C4's batch i, as B_K↑.

The holes carried to C8′'s harness list are closed here:
- every root is resolved before it is written or compared (CodeRabbit on #394);
- a cached record is checked against the checkpoint it would come from whenever it exists, also when
  the step's prompt set is partial (CodeRabbit on #394), and so is every cached KU state;
- ``read`` refuses a KU file written under other code or tables (CodeRabbit on #394) and fingerprints
  every record and KU file it reads (CodeRabbit on #394, A0′'s records);
- an empty gate refuses; ``train`` resuming behind an orphaned checkpoint removes it (``c8p``'s fixes);
- c_M is checked against ``place.json`` and C_UP against U3's ``place.json`` before training.

1. ``place`` — c_M by trials of 16 updates (``train --arm BKM --factor c --until 272``).
2. ``train --arm BKM`` (c_M from ``place.json``) and ``train --arm BKD`` (C_UP), each to 384.
3. ``hcheck`` — H-size, H-rep (drifts only; TARGET's inputs recomputed from the checkpoints).
4. ``records --arm A`` — C4's records on rule T's states (B_K↑'s grid), BKM and BKD.
5. ``measure --arm A`` — KU (KB beside) per saved state of BKD (and of BKM, beside).
6. ``read`` — R_size, R_rep, R_size_final and R_dense (tier 1).

    python -m trackC_writeup.c8ph place --out <dir>
    METS_DATA=<main>/data python -m trackC_writeup.c8ph read --out <dir>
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
from typing import List, Optional, Sequence

import numpy as np

from trackA_force.a1a import DATA, REPO, V1
from trackC_writeup import c4_train as ct
from trackC_writeup import c4pdf_rules as rl
from trackC_writeup import c4pdf_train as pt
from trackC_writeup import c8_causal as cc8
from trackC_writeup import c8p
from trackC_writeup import c8ph_rules as rh

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/h")
U1F_HCHECK = DATA / "trackC/c8p/2026-11-30-u1f/hcheck.json"
U3_PLACE = DATA / "trackC/c8/2026-11-29-u3/place.json"
U2_BKUP = DATA / "trackC/c8p/2026-11-30-u2/depth_BKup.json"
U4_OUT = DATA / "trackC/c8/2026-11-29-u4"
ARMS = ("BKM", "BKD")


class C8phRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ph.py").read_bytes()).hexdigest()[:12]


def codes() -> dict:
    return {"c8ph": code_sha(), "c8ph_rules": rh.code_sha(), "c8p": c8p.code_sha(), "c8_causal": cc8.code_sha(),
            "c4_train": ct.code_sha(), "c4pdf_rules": rl.code_sha()}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_inputs() -> None:
    """The placement constants are the files' (sha) and U3's accepted factor is C_UP."""
    for p, want in ((U1F_HCHECK, rh.U1F_HCHECK), (U3_PLACE, rh.U3_PLACE)):
        if _sha(p)[:12] != want:
            raise C8phRefused(f"{p}: sha256 {_sha(p)[:12]}, the rules copied from {want}")
    pl = json.loads(U3_PLACE.read_text())
    h = json.loads(U1F_HCHECK.read_text())["H-late"]
    if pl["accepted"] != rh.C_UP or pl["bk"] != rh.INC_K or h["inc_L"] != rh.INC_L \
            or [tuple(t) for t in pl["trials"]] != list(rh.U3_TRIALS):
        raise C8phRefused("the rules' constants differ from U1's hcheck.json or U3's place.json")


BKL_CKPT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/u1f/BKL/ckpt")


def _norm(sd) -> float:
    return float(np.sqrt(sum(float(np.sum(v.astype(np.float64) ** 2)) for v in sd.values())))


def check_target() -> dict:
    """TARGET's three numbers, recomputed from A0's 256 and BKL's 288, 304 (finding 1 on #397)."""
    a0, l288, l304 = (pt._sd(p) for p in (cc8._a0_256(), BKL_CKPT / "step288", BKL_CKPT / "step304"))
    got = {"NORM_A0_256": _norm(a0), "NORM_L_288": _norm(l288),
           "STEP_L": _norm({k: l304[k].astype(np.float64) - l288[k].astype(np.float64) for k in l288})}
    bad = {k: v for k, v in got.items() if abs(v - getattr(rh, k)) > 1e-9 * getattr(rh, k)}
    if bad:
        raise C8phRefused(f"TARGET's inputs differ from the checkpoints: {bad}")
    return got


def arm_dir(root: Path, arm: str, c: float) -> Path:
    return root.resolve() / f"{arm}_c{c:.4f}"


def ckpt(root: Path, arm: str, c: float, s: int) -> Path:
    return arm_dir(root, arm, c) / "ckpt" / f"step{s}"


def accepted_c(out: Path) -> float:
    rec = json.loads((out / "place.json").read_text())
    if rec.get("accepted") is None:
        raise C8phRefused(f"{out / 'place.json'}: no accepted c")
    return float(rec["accepted"])


def factor_of(arm: str, out: Optional[Path], given: Optional[float]) -> float:
    if arm == "BKD":
        if given is not None and given != rh.C_UP:
            raise C8phRefused(f"BKD is B_K↑'s recipe, c = {rh.C_UP}")
        return rh.C_UP
    if given is not None:
        return given
    if out is None:
        raise C8phRefused("BKM needs --factor or --out with an accepted place.json")
    return accepted_c(out)


# ---------------------------------------------------------------- train

def train(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    check_inputs()
    arm, root = a.arm, Path(a.root).resolve()
    out = Path(a.out).resolve() if a.out else None
    c = factor_of(arm, out, a.factor)
    upto = a.until or rh.until(arm)
    if arm == "BKM" and upto > rh.UP_AT and (out is None or accepted_c(out) != c):
        raise C8phRefused(f"BKM past {rh.UP_AT} only at place.json's accepted c")
    torch, device = ct._torch()
    import transformers
    d = arm_dir(root, arm, c)
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    rows = ct.open_rows(ct.ROOT)
    model, opt, s0 = cc8._init_state("BKup", device, d)        # A0's 256 + rebuilt moments, step-checked
    saves = rh.saves(arm)
    cs = codes()
    state, start = d / "resume.pt", s0
    if state.exists():
        r0 = torch.load(state, map_location=device, weights_only=False)
        if r0["code"] != cs:
            raise C8phRefused(f"resume state from code {r0['code']}, now {cs}")
        model.load_state_dict(r0["model"])
        opt.load_state_dict(r0["opt"])
        start = int(r0["step"])
    if upto <= start:
        print(json.dumps({"arm": arm, "c": c, "resume_step": start, "nothing_to_train": True}))
        return 0
    meta_p = d / "meta.json"
    if meta_p.exists():
        m0 = json.loads(meta_p.read_text())
        if m0["n_micro"] != a.n_micro or m0["compile"] != a.compile or m0["factor"] != c:
            raise C8phRefused(f"{arm} began with n_micro {m0['n_micro']}, compile {m0['compile']}, c {m0['factor']}")
    else:
        ct._jdump(meta_p, {"design": "trackC_writeup/design-C8ph.md", "arm": arm, "code": cs, "factor": c,
                           "n_micro": a.n_micro, "compile": a.compile, "attn": "sdpa",
                           "amp": "bf16 autocast, float32 master", "tf32": False,
                           "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                           "transformers": transformers.__version__,
                           "init": ["A0", rh.BRANCH_FROM, "moments as B_K (c4pdf_bk._moments)"],
                           "rate": f"{c} x peak for {rh.BRANCH_FROM + 1}-{rh.UP_AT}, then peak",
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
        r = ct.step_once(fwd, opt, x, rh.rate_factor(s, c) * ct.PEAK, a.n_micro)
        if not math.isfinite(r["loss"]):
            raise C8phRefused(f"{arm} step {s}: loss {r['loss']}")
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
                raise C8phRefused(f"{arm} diverged at update {dv} of this segment: stopped at {s}")
        if s % 10 == 0 or s == upto or s - s0 <= 2:
            print(json.dumps({"arm": arm, "step": s, "lr": r["lr"]}), flush=True)   # no loss printed (unread)
    log.close()
    print(json.dumps({"done": arm, "c": c, "until": upto, "wall_s": round(time.time() - t0)}), flush=True)
    return 0


# ---------------------------------------------------------------- place (drift at 272 only)

def place(a) -> int:
    check_inputs()
    tgt = check_target()
    root, out = Path(a.root).resolve(), Path(a.out).resolve()
    a0 = cc8._a0_256()
    p = out / "place.json"
    rec = json.loads(p.read_text()) if p.exists() else {"code": codes(), "target": rh.TARGET, "tol": rh.TOL,
                                                        "target_inputs": tgt, "trials": [], "accepted": None}
    if rec["code"] != codes():
        raise C8phRefused(f"{p}: written by code {rec['code']}")
    while rec["accepted"] is None:
        n = len(rec["trials"])
        if n >= rh.MAX_TRIALS:
            rec["refused"] = f"no c within {rh.TOL:.4g} of {rh.TARGET:.6f} in {n} trials"
            ct._jdump(p, rec)
            raise C8phRefused(rec["refused"])
        c = round(rh.next_c([tuple(t) for t in rec["trials"]]), 4)
        cmd = [sys.executable, "-m", "trackC_writeup.c8ph", "train", "--arm", "BKM", "--factor", f"{c}",
               "--until", str(rh.UP_AT), "--root", str(root), "--n-micro", str(a.n_micro)]
        if not a.compile:
            cmd.append("--no-compile")
        subprocess.run(cmd, check=True)
        dc = cc8.drift(ckpt(root, "BKM", c, rh.UP_AT), a0)
        rec["trials"].append([c, dc])
        print(json.dumps({"trial": n + 1, "c": c, "drift_272": round(dc, 6), "target": round(rh.TARGET, 6),
                          "tol": round(rh.TOL, 6)}), flush=True)
        if rh.accepted(dc):
            rec["accepted"] = c
            rec["root"] = str(arm_dir(root, "BKM", c))
        ct._jdump(p, rec)
    print(json.dumps({"accepted": rec["accepted"]}))
    return 0


# ---------------------------------------------------------------- H-size, H-rep

def hcheck(a) -> int:
    check_inputs()
    check_target()
    root, out = Path(a.root).resolve(), Path(a.out).resolve()
    c = accepted_c(out)
    a0 = cc8._a0_256()
    inc_m = cc8.drift(ckpt(root, "BKM", c, rh.UP_AT), a0)
    inc_k = cc8.drift(ct.ckpt_dir(pt.ROOT, "BK", rh.UP_AT), a0)
    up = cc8.arm_dir(cc8.ROOT, "BKup", rh.C_UP) / "ckpt" / f"step{rh.UP_AT}"
    rep = cc8.drift(ckpt(root, "BKD", rh.C_UP, rh.UP_AT), up)
    rec = {"code": codes(), "c_M": c, "bkm_dir": str(arm_dir(root, "BKM", c)),
           "bkd_dir": str(arm_dir(root, "BKD", rh.C_UP)), "bkup_272": str(up.resolve()),
           "H-size": rh.h_size(inc_m, inc_k), "H-rep": rh.h_rep(rep)}
    ct._jdump(out / "hcheck.json", rec)
    print(json.dumps({"H-size": rec["H-size"]["pass"], "H-rep": rec["H-rep"]["pass"]}))
    return 0


# ---------------------------------------------------------------- records (BKM, rule T's states)

def records(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c4_read as cr
    from transformers import AutoTokenizer
    root, out = Path(a.root).resolve(), Path(a.out).resolve()
    rdir = out / "records_root"
    arm = a.arm
    c = factor_of(arm, out, None)
    torch, device = cr.c._torch_setup()
    tok = AutoTokenizer.from_pretrained(cr.TOKENIZER[0], revision=cr.TOKENIZER[1])
    first = True
    for s in rh.T_STATES:
        d = ckpt(root, arm, c, s)
        have = [f for f in (cr.rec_path(rdir, arm, s, p) for p in V1) if f.exists()]
        bad = [str(f) for f in have if not c8p._source_ok(f, d)]
        if bad:
            raise C8phRefused(f"cached records from another source: {bad[:2]}")
        if len(have) == len(V1):
            continue
        if not d.exists():
            raise C8phRefused(f"{d}: missing")
        model = cr.load_local(d, device)
        cr._records_of(model, tok, device, rdir, arm, s, str(d))
        if first:
            r = json.loads(cr.rec_path(rdir, arm, s, V1[0]).read_text())
            print(f"first record populated: {arm} step {s}, n {r['n']}", flush=True)
            first = False
        del model
        torch.cuda.empty_cache()
    print(json.dumps({"arm": arm, "records": len(rh.T_STATES)}), flush=True)
    return 0


# ---------------------------------------------------------------- KU per state

def measure(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c2_aniso as c2
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c8_stats as cs8
    from trackC_writeup import c8_stats_rules as sr
    root, out = Path(a.root).resolve(), Path(a.out).resolve()
    c = factor_of(a.arm, out, None)
    torch, device = c2._torch_setup()
    T = cs8.load_tables(U4_OUT)
    rows = ct.open_rows(ct.ROOT)
    x_all = torch.from_numpy(np.asarray(rows[sr.EVAL_ROWS[0]:sr.EVAL_ROWS[1]]).astype(np.int64)).to(device)
    states = list(rh.saves(a.arm))
    miss = [s for s in states if not ckpt(root, a.arm, c, s).exists()]
    if miss:
        raise C8phRefused(f"{a.arm}: checkpoints missing at {miss[:5]}")
    f = out / f"ku_{a.arm}.json"
    res = json.loads(f.read_text()) if f.exists() else {"code": ku_codes(), "rules": rh.code_sha(), "arm": a.arm,
                                                         "c": c, "tables_sha256": T["sha256"], "per_step": {}}
    if res["code"] != ku_codes() or res["tables_sha256"] != T["sha256"] or res["c"] != c:
        raise C8phRefused(f"{f}: written by code {res['code']} on tables {res['tables_sha256'][:12]}, c {res['c']}")
    first = not res["per_step"]
    for s in states:
        src = str(ckpt(root, a.arm, c, s))
        if str(s) in res["per_step"]:
            if res["per_step"][str(s)]["source"] != src:
                raise C8phRefused(f"{f} step {s}: from another source")
            continue
        mdl = cr.load_local(Path(src), device)
        rec = cs8.measure_state(mdl, x_all, T, torch, device)
        rec["source"] = src
        if not all(np.isfinite(rec[k]) for k in ("KU", "KB")) or rec["n_kb"] < rec["n"] // 2:
            raise C8phRefused(f"{a.arm} step {s}: not populated {rec}")
        res["per_step"][str(s)] = rec
        ct._jdump(f, res)
        if first:
            print(f"first state populated: {a.arm} step {s}, n {rec['n']}, KU finite", flush=True)
            first = False
        del mdl
        torch.cuda.empty_cache()
    print(json.dumps({"arm": a.arm, "states": len(res["per_step"])}), flush=True)
    return 0


def ku_codes() -> dict:
    """KU's producers: this file, and `c8_stats` / `c8_stats_rules`, which compute it (finding 4 on #397)."""
    from trackC_writeup import c8_stats as cs8
    from trackC_writeup import c8_stats_rules as sr
    return {"c8ph": code_sha(), "c8_stats": cs8.code_sha(), "c8_stats_rules": sr.code_sha()}


def load_ku(out: Path, arm: str, root: Path, c: float, tables_sha: str) -> dict:
    f = out / f"ku_{arm}.json"
    d = json.loads(f.read_text())
    if d["code"] != ku_codes() or d["tables_sha256"] != tables_sha or d["c"] != c:
        raise C8phRefused(f"{f}: written by code {d['code']} on tables {d['tables_sha256'][:12]}, c {d['c']}")
    bad = [s for s, v in d["per_step"].items() if v["source"] != str(ckpt(root, arm, c, int(s)))]
    if bad:
        raise C8phRefused(f"{f}: states {bad[:3]} from another source")
    return {"ku": {int(s): v["KU"] for s, v in d["per_step"].items()}, "sha256": _sha(f)}


# ---------------------------------------------------------------- read

def read(a) -> int:
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c4pdf_read as pr
    from trackC_writeup import c8_read as c8r
    from trackC_writeup import c8_stats as cs8
    root, out = Path(a.root).resolve(), Path(a.out).resolve()
    hc = json.loads((out / "hcheck.json").read_text())
    c = accepted_c(out)
    if hc["c_M"] != c or hc["bkm_dir"] != str(arm_dir(root, "BKM", c)):
        raise C8phRefused("hcheck.json measured another BKM")
    rdir = out / "records_root"
    st = list(rh.T_STATES)
    arms_tau = pr.gated_arms()
    tr_of = {}
    for arm, ca in (("BKM", c), ("BKD", rh.C_UP)):
        bad = [(s, p) for s in st for p in V1 if not c8p._source_ok(cr.rec_path(rdir, arm, s, p), ckpt(root, arm, ca, s))]
        if bad:
            raise C8phRefused(f"records not from {arm_dir(root, arm, ca)}: {bad[:3]}")
        mats = pr.mats_of(pr.load_recs(rdir, arm, st), st, arms_tau)
        tr_of[arm] = {k: rl.transient(mats[k], st) for k in arms_tau}
    tr = tr_of["BKM"]
    r_size = rh.r_size({k: tr[k]["present"] for k in arms_tau}, {k: tr[k].get("onset") for k in arms_tau},
                       hc["H-size"]["pass"])
    r_rep = rh.r_rep({k: tr_of["BKD"][k]["present"] for k in arms_tau})
    T_sha = cs8.load_tables(U4_OUT)["sha256"]
    kd = load_ku(out, "BKD", root, rh.C_UP, T_sha)
    up_saved = [s for s in cc8.save_steps("BKup", rh.UP_AT)]
    dense = rh.r_dense(kd["ku"], hc["H-rep"]["pass"], up_saved)
    u2 = {int(s): v["KU"] for s, v in json.loads(U2_BKUP.read_text())["per_step"].items()}
    dense["beside"]["BKD_vs_U2_BKup_KU"] = {s: [kd["ku"][s], u2[s]] for s in up_saved if s in kd["ku"] and s in u2}
    km = load_ku(out, "BKM", root, c, T_sha)
    res = {"rules": {"c8ph_rules": rh.code_sha(), "c4pdf_rules": rl.code_sha()}, "code": codes(), "tier": 1,
           "gated": list(arms_tau), "c_M": c, "H-size": hc["H-size"]["pass"], "H-rep": hc["H-rep"]["pass"],
           "inputs": {"hcheck_sha256": _sha(out / "hcheck.json"), "place_sha256": _sha(out / "place.json"),
                      **{f"{arm}_records": {"dir": str(rdir / arm), "states": [st[0], st[-1], len(st)],
                                            "sha256": c8r._records_sha(rdir, arm, st)} for arm in ("BKM", "BKD")},
                      "ku_BKD_sha256": kd["sha256"], "ku_BKM_sha256": km["sha256"],
                      "u2_bkup_sha256": _sha(U2_BKUP), "tables_sha256": T_sha},
           "per_tau": tr, "per_tau_BKD": tr_of["BKD"], "R_size": r_size, "R_rep": r_rep,
           "R_size_final": rh.qualify(r_size, r_rep), "dense": dense,
           "beside_BKM_KU": {"min": min(v for s, v in km["ku"].items() if s > rh.BRANCH_FROM),
                             "at": min((s for s in km["ku"] if s > rh.BRANCH_FROM), key=lambda s: km["ku"][s])}}
    ct._jdump(out / "reading.json", res)
    print(json.dumps({"R_size": r_size, "R_rep": r_rep, "R_size_final": res["R_size_final"], "R_dense": dense["R_dense"],
                      **{k: (v["present"], v.get("onset")) for k, v in tr.items()}}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="c8ph")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("train")
    q.add_argument("--arm", required=True, choices=ARMS)
    q.add_argument("--factor", type=float)
    q.add_argument("--out", help="the (h) data dir holding place.json (BKM past 272)")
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
    for name in ("hcheck", "records", "measure", "read"):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
        q.add_argument("--root", default=str(ROOT))
        if name in ("measure", "records"):
            q.add_argument("--arm", required=True, choices=ARMS)
    a = p.parse_args(argv)
    return {"train": train, "place": place, "hcheck": hcheck, "records": records, "measure": measure,
            "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
