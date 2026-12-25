"""
trackC_writeup/c8ps3w.py — C8′ (s3w), Blocked 251 (b): F256 / H256 split by m and v (`design-C8ps3w.md`, read as
description). (s3t)'s reader with G replaced by H: the four runs (`c8ps3w_train.py`) are checked against their table
and sources, recorded by (n2)'s producer unchanged at S's four states, and read as S_FH = S(XFH − XFH0) and
S_HF = S(XHF − XHF0) at 288–352 by `c8ps1`'s count; the diagonal S_FF and S_HH per item from (s3f)'s and (s3h)'s pinned
read records; the allowance from (s3t)'s pinned re-run gap. The rule is (s3t)'s `summarise` / `describe`, called with
F/H in its F/G slots and relabelled. Pushed before any record is made.

    export METS_DATA=/run/media/system/WDS_500/Mets/data; O="$METS_DATA/trackC/c8p/2026-12-20-s3w"
    python -m trackC_writeup.c8ps3w check --run XFH_3                        # CPU
    python -m trackC_writeup.c8ps3w arm-records --run XFH_3 --out "$O/arm"   # ≈ 4 GPU-min
    python -m trackC_writeup.c8ps3w read --out "$O"                          # CPU
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps3m as rm
from trackC_writeup import c8ps3t as t3
from trackC_writeup import c8ps3t_train as tt
from trackC_writeup import c8ps3v as rv
from trackC_writeup import c8ps3w_train as tw

DESIGN = "trackC_writeup/design-C8ps3w.md"
RUNS = tuple(tw.RUNS)
CONTROL = dict(tw.CONTROL)
ROOTS = {r: tw.ROOT / r for r in RUNS}
OUT = "trackC/c8p/2026-12-20-s3w"
STATES = s1.STATES                                    # 288, 304, 320, 352
#: the diagonal: (record, its full sha256, the key under "S")
DIAG = {"FF": ("trackC/c8p/2026-12-12-s3f/read.json",
               "4ec7d20299211b28ee5b4670de58bade0ecf7f91317e3de2817c604d1a08cd18", "F"),
        "HH": ("trackC/c8p/2026-12-18-s3h/read.json",
               "17a4641d34954cc332213b292beb3c99df143ef63d11d86b02eed8d403808385", "H")}
#: (s3t)'s read: its re-run gap sets the allowance; its code-matched S_FF is a beside
S3T = ("trackC/c8p/2026-12-17-s3t/read.json", "3625e5ac5255b9cde4e954291919d6692dd4db9e19cdaad3ab78efc29a56b446")
RELABEL = {"FF": "FF", "FG": "FH", "GF": "HF", "GG": "HH"}


class C8ps3wRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8ps3w.py", "trackC_writeup/c8ps3w_train.py", "trackC_writeup/c8ps3t.py",
              "trackC_writeup/c8ps3t_train.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- the rule (pure; (s3t)'s, relabelled)

def relabel(summ: dict) -> dict:
    """(s3t)'s summary with its G slot renamed H (keys of S, ci_S, S_over_S_E)."""
    out = dict(summ)
    for k in ("S", "ci_S", "S_over_S_E"):
        out[k] = {RELABEL[x]: v for x, v in summ[k].items()}
    return out


def summarise(sFF, sFH, sHF, sHH, sE, gap: Optional[float]) -> dict:
    """The design's rule: (s3t)'s `summarise` with F/H in its F/G slots, then relabelled."""
    return relabel(t3.summarise(sFF, sFH, sHF, sHH, sE, gap=gap))


def _pinned(rel_sha) -> dict:
    rel, sha = rel_sha
    p = s1.DATA / rel
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != sha:
        raise C8ps3wRefused(f"{p}: sha256 {got[:12]}, pinned {sha[:12]}")
    return json.loads(p.read_text())


def s3t_gap() -> float:
    r = _pinned(S3T)
    g = r["summary"]["rerun_gap"]
    if not np.isfinite(g):
        raise C8ps3wRefused(f"(s3t)'s gap {g}")
    return float(g)


def diag_items(cell: str, n: int, tau=s1.BAR_TAU) -> list:
    rel, sha, key = DIAG[cell]
    r = _pinned((rel, sha))
    x = r["S"][key][str(tau) if str(tau) in r["S"][key] else f"{tau}"]
    if len(x) != n or float(r.get("tau")) != float(tau) or r.get("k") != n:
        raise C8ps3wRefused(f"{rel}: {len(x)} items at τ {r.get('tau')}, k {r.get('k')}; want {n}")
    return x


# ---------------------------------------------------------------- checks

def check(run: str) -> dict:
    """(s3t)'s check on this unit's runs: wrapper digest, done, readable, meta.json against the table and sources,
    the trainer's code, lr per update, step-256 weights A0's, and each arm against its control."""
    from core import train_guard as tg
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8pop_twin as twn
    from trackC_writeup import c8ps1e as se
    if run not in RUNS:
        raise C8ps3wRefused(f"run {run}")
    tw.extend()          # at call time, not import (a test reads c8ps3t_train's own table): tt.high / rate / SOURCES
    b = ROOTS[run]
    got = json.loads((b / tw.WRAPPER).read_text()) if (b / tw.WRAPPER).exists() else None
    if got != {"c8ps3w_train": tw.code_sha()}:
        raise C8ps3wRefused(f"{run} was not started by this c8ps3w_train: {got}")
    if tg.refusal(b) is not None:
        raise C8ps3wRefused(f"{run} was refused: {tg.refusal(b)}")
    if not (b / "done.json").exists():
        raise C8ps3wRefused(f"{run} has no done.json")
    for s in (tt.EARLY,) + STATES:
        tg.check_readable(b, s)
    m = json.loads((b / "meta.json").read_text())
    mx, src = m.get("mix") or {}, m.get("sources") or {}
    m_name, v_name, _ = tw.RUNS[run]
    if m.get("seed_order") != tt.SEED_ORDER or m.get("perm_sha256") != "f35f66d80f48" \
            or m.get("m_source") != m_name or m.get("v_source") != v_name or m.get("high") != list(tt.high(run)) \
            or m.get("from") != tt.EARLY or m.get("until") != tt.UNTIL \
            or not (mx.get("weights_bit_equal") and mx.get("moments_bit_equal")) or mx.get("opt_step") != [tt.EARLY] \
            or mx.get("foreign_half") != "m" \
            or src.get("m", {}).get("name") != m_name or src.get("v", {}).get("name") != v_name \
            or not str(src.get("m", {}).get("sha256", "")).startswith(tt.SOURCES[m_name][1]) \
            or not str(src.get("v", {}).get("sha256", "")).startswith(tt.SOURCES[v_name][1]):
        raise C8ps3wRefused(f"{run}'s meta.json does not match its table: {json.dumps(m)[:500]}")
    if m.get("code") != tt.codes():
        raise C8ps3wRefused(f"{run} was trained by other code: {m.get('code')}")
    lg = se._log(b)
    if sorted(lg) != list(range(tt.EARLY + 1, tt.UNTIL + 1)):
        raise C8ps3wRefused(f"{run}'s log covers {min(lg)}–{max(lg)} ({len(lg)} updates)")
    bad = [s for s in lg if not np.isclose(lg[s]["lr"], tt.rate(run, s) * cp.PEAK, rtol=1e-9, atol=0)]
    if bad:
        raise C8ps3wRefused(f"{run}: lr off its table at {bad[:5]}")
    from safetensors.numpy import load_file
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_train as pt
    a0 = pt._sd(ct.ckpt_dir(pt.C4_ROOT, "A0", tt.EARLY))
    got_w = load_file(str(b / "ckpt" / f"step{tt.EARLY}" / "model.safetensors"))
    res = {"run": run, "updates": len(lg), "mix": mx, "sources": src,
           "start": rm.same_tensors(a0, got_w, f"{run}'s step {tt.EARLY}")}
    ctl = CONTROL.get(run)
    if ctl is not None:
        lc = se._log(ROOTS[ctl])
        d0 = abs(lg[tt.EARLY + 1]["loss"] - lc[tt.EARLY + 1]["loss"])
        same0 = rv._same_bytes(b / "ckpt" / f"step{tt.EARLY}", ROOTS[ctl] / "ckpt" / f"step{tt.EARLY}")
        differ = not rv._same_bytes(b / "ckpt" / f"step{STATES[-1]}", ROOTS[ctl] / "ckpt" / f"step{STATES[-1]}")
        if d0 > twn.LOSS0_TOL or not same0 or not differ:
            raise C8ps3wRefused(f"{run} against {ctl}: first loss differs by {d0:.2e}, start shared {same0}, "
                                f"end differs {differ}")
        res.update(control=ctl, first_loss_diff=d0, start_shared=same0, end_differs=differ)
    print(json.dumps({"check": "pass", **{k: v for k, v in res.items() if k != "sources"}}))
    return res


# ---------------------------------------------------------------- records

def _check_rec(r: dict, run: str, s: int, item_sha: str, f: Path) -> None:
    from trackC_writeup import c8pn2 as n2
    if r.get("code") != n2.code_sha() or r.get("deps") != n2.deps() or r.get("arm") != run \
            or r.get("step") != s or r.get("item_sha") != item_sha \
            or Path(r.get("source", "")).resolve() != (ROOTS[run] / "ckpt" / f"step{s}").resolve():
        raise C8ps3wRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def arm_records(a) -> int:
    """(p)'s and (n2)'s producer unchanged, at the run's four S states."""
    from core import library
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn2 as n2
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    from trackC_writeup import c8pp as pp
    run = a.run
    if run not in RUNS:
        raise C8ps3wRefused(f"arm-records needs --run {'|'.join(RUNS)}")
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT / "arm").resolve():
        raise C8ps3wRefused(f"--out {out} is not {s1.DATA / OUT / 'arm'}")
    pp._ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ps3wRefused("the library's val prefix is not the one U1c read")
    check(run)
    items = n2._items()
    torch, device, tok, cr = cm._setup()
    first = True
    for s in STATES:
        todo = []
        for it in items:
            f = n2.rec_path(out, run, s, it.key)
            if f.exists():
                _check_rec(json.loads(f.read_text()), run, s, it.sha256, f)
            else:
                todo.append(it)
        if not todo:
            continue
        ck = ROOTS[run] / "ckpt" / f"step{s}"
        model = cr.load_local(ck, device)
        n_states = model.config.num_hidden_layers + 1
        for it in todo:
            rec = n2._record(model, tok, device, it, run, s, ck, n_states)
            f = n2.rec_path(out, run, s, it.key)
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec) + "\n")  # json-writer: one forward pass's raw record, read back by read
            os.replace(tmp, f)
            if first:
                print(f"first record populated: {run} {s} {it.key} n {rec['n']}", flush=True)   # no count printed
                first = False
        del model
        torch.cuda.empty_cache()
    return 0


# ---------------------------------------------------------------- the read

def counts(run: str, items, taus=s1.TAUS) -> dict:
    from trackC_writeup import c8pn2 as n2
    base = s1.DATA / OUT / "arm"
    c = {k: np.zeros((len(items), len(STATES)), int) for k in taus}
    for j, it in enumerate(items):
        for i, s in enumerate(STATES):
            f = n2.rec_path(base, run, s, it.key)
            r = json.loads(f.read_text())
            _check_rec(r, run, s, it.sha256, f)
            for k in taus:
                c[k][j, i] = s1.count_of(r["e1c"], k)
    return c


def _logs_beside() -> dict:
    from trackC_writeup import c8ps1e as se
    from trackC_writeup import c8ps3f_train as tf
    out = {}
    roots = [(r, ROOTS[r]) for r in RUNS] + [("XF_3", tf.ROOT / "XF_3"), ("XH_3", tw.ROOT.parent / "s3h" / "XH_3"),
                                             (rv.E, rv.ROOTS[rv.E])]
    for x, root in roots:
        lg = se._log(root)
        out[x] = {}
        for name, (a, b) in (("window", (257, 272)), ("after", (273, 288))):
            rows = [lg[s] for s in range(a, b + 1)]
            out[x][name] = {"loss": float(np.mean([r["loss"] for r in rows])),
                            "grad_norm": float(np.mean([r["grad_norm"] for r in rows]))}
    return out


def read(a) -> int:
    from core import library
    from core.records import write_record
    from trackC_writeup import c8pn2 as n2
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT).resolve():
        raise C8ps3wRefused(f"--out {out} is not {s1.DATA / OUT}")
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ps3wRefused("the library's val prefix is not the one U1c read (the diagonal is paired by position)")
    chk = {r: check(r) for r in RUNS}
    items = n2._items()
    cal = rv.calibration(items)
    if not all(cal["checks"].values()):
        raise C8ps3wRefused(f"calibration failed: {cal['checks']}")
    c = {r: counts(r, items) for r in RUNS}
    sFH, sHF = rv.s_of(c["XFH_3"], c["XFH0_3"]), rv.s_of(c["XHF_3"], c["XHF0_3"])
    t = s1.BAR_TAU
    sFF, sHH = diag_items("FF", len(items)), diag_items("HH", len(items))
    gap = s3t_gap()
    summ = summarise(sFF, sFH[t], sHF[t], sHH, cal["SE"][t], gap)
    s3t = _pinned(S3T)
    sFFr = s3t["S"]["FF_rerun"][str(t) if str(t) in s3t["S"]["FF_rerun"] else f"{t}"]
    idx = rv.boot_idx(len(items))
    own = {r: rv.s_of(c[r], cal["twin_early"]) for r in ("XFH0_3", "XHF0_3")}
    beside = {
        "S_all_taus": {"FH": {k: float(np.mean(v)) for k, v in sFH.items()},
                       "HF": {k: float(np.mean(v)) for k, v in sHF.items()}},
        "swap_own_excess": {f"{r}_minus_BK3": {"mean": float(np.mean(own[r][t])), "ci": rv.ci_of(own[r][t], idx)}
                            for r in own},
        "per_state": {r: {"states": list(STATES), "mean_count": np.asarray(c[r][t]).mean(axis=0).tolist()} for r in RUNS},
        "logs": _logs_beside(),
        "with_code_matched_FF": summarise(sFFr, sFH[t], sHF[t], sHH, cal["SE"][t], None),
        "s3t_FG": {k: s3t["summary"][k] for k in ("share_m", "ci_share_m", "D", "ci_D", "wording")},
    }
    body = {"design": DESIGN, "code": code_sha(), "tau": t, "split": "val", "k": len(items),
            "checks": {r: {k: v for k, v in chk[r].items() if k != "sources"} for r in RUNS},
            "sources": {r: chk[r]["sources"] for r in CONTROL}, "diag": {k: v[:2] for k, v in DIAG.items()},
            "s3t": list(S3T), "calibration": cal["checks"], "S_E_cal": cal["S_E"],
            "summary": summ, "S": {"FH": sFH, "HF": sHF}, "beside": beside}
    write_record(out / "read.json", body, require=(("summary", "ci_D"), ("summary", "ci_dm")),
                 allow_constant={"checks": "identical starts give equal first losses", "calibration": "booleans",
                                 "sources": "digests", "diag": "pinned paths and digests", "s3t": "a pinned path and digest",
                                 "summary/ci_D": "every item's D equal gives a zero-width CI, a valid answer",
                                 "summary/ci_dm": "every item's dm equal gives a zero-width CI, a valid answer"})
    print(json.dumps({k: summ[k] for k in ("S", "S_over_S_E", "D", "ci_D", "share_m", "ci_share_m", "I", "ci_I",
                                           "rerun_gap", "allowance", "wording")}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="c8ps3w")
    ap.add_argument("cmd", choices=("check", "arm-records", "read"))
    ap.add_argument("--run", choices=RUNS)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        check(a.run)
        return 0
    return {"arm-records": arm_records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
