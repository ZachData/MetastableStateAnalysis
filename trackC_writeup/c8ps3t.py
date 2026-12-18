"""
trackC_writeup/c8ps3t.py — C8′ (s3t), X6c: F256 / G256 split by m and v (`design-C8ps3t.md`, read as description).
The four runs (``c8ps3t_train.py``) are checked against their table and sources, recorded by (n2)'s producer unchanged
at S's four states, and read as S_FG = S(XFG − XFG0) and S_GF = S(XGF − XGF0) at 288–352 by `c8ps1`'s count; the 2 × 2's
diagonal S_FF and S_GG per item from (s3f)'s and (s3g)'s pinned read records. ``summarise`` and ``describe`` are the
design's rule, pure (tested in `tests/test_trackC_c8ps3t.py`). Pushed before any record is made.

    export METS_DATA=/run/media/system/WDS_500/Mets/data; O="$METS_DATA/trackC/c8p/2026-12-17-s3t"
    python -m trackC_writeup.c8ps3t check --run XFG_3                        # CPU
    python -m trackC_writeup.c8ps3t arm-records --run XFG_3 --out "$O/arm"   # ≈ 4 GPU-min
    python -m trackC_writeup.c8ps3t read --out "$O"                          # CPU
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
from trackC_writeup import c8ps3t_train as tt
from trackC_writeup import c8ps3u_train as tu
from trackC_writeup import c8ps3v as rv

DESIGN = "trackC_writeup/design-C8ps3t.md"
RUNS = tuple(r for r in tt.RUNS if r not in tu.RUNS)   # the 2 × 2's off-diagonal arms and their controls
RERUN = tuple(tu.RUNS)                                # the diagonal re-run (design, "Amended 2026-12-17")
tu.extend()                                           # so tt.high / tt.rate read RERUN's rows too
CONTROL = {**tt.CONTROL, **tu.CONTROL}
ROOTS = {r: tt.ROOT / r for r in RUNS + RERUN}
OUT = "trackC/c8p/2026-12-17-s3t"
STATES = s1.STATES                                # 288, 304, 320, 352
#: the diagonal: (record, its full sha256, the key under "S")
DIAG = {"FF": ("trackC/c8p/2026-12-12-s3f/read.json",
               "4ec7d20299211b28ee5b4670de58bade0ecf7f91317e3de2817c604d1a08cd18", "F"),
        "GG": ("trackC/c8p/2026-12-14-s3g/read.json",
               "5abe228112d9a62efe1f733935f1ef98db8a112df56f0cdc83f2252a656bee3b", "G")}
MID = 0.5                                         # placed: share_m against the midpoint (design, Worth challenging 4)
NO_SPLIT = "the two foreign states' spread is not separated on these items: no split read"
IN_M = "the spread between the two foreign states is mostly in their first moment"
IN_V = "the spread is mostly in their second moment"
BOTH = "not separated: m and v each carry part"
IN_M_NOISE = "leans to the first moment on items, by less than the re-run allowance: not separated from run noise"
IN_V_NOISE = "leans to the second moment on items, by less than the re-run allowance: not separated from run noise"


class C8ps3tRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8ps3t.py", "trackC_writeup/c8ps3t_train.py", "trackC_writeup/c8ps3u_train.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- the rule (pure)

def cells(sFF, sFG, sGF, sGG) -> dict:
    """Per-item D, Δm, Δv, I of the 2 × 2 (S_xy: m from x, v from y). Δm + Δv = D exactly."""
    sFF, sFG, sGF, sGG = (np.asarray(x, float) for x in (sFF, sFG, sGF, sGG))
    return {"D": sGG - sFF, "dm": 0.5 * ((sGF - sFF) + (sGG - sFG)), "dv": 0.5 * ((sFG - sFF) + (sGG - sGF)),
            "I": sGG - sGF - sFG + sFF}


def describe(ci_D: Sequence[float], ci_share: Optional[Sequence[float]], allow: float = 0.0) -> str:
    """The design's table, first match wins (description: no label is registered). ``allow`` is the re-run
    allowance on share_m (design, "Amended 2026-12-17"): a CI must clear 0.5 by it to read m or v."""
    if not allow >= 0:
        raise C8ps3tRefused(f"allowance {allow}")
    if ci_D[0] <= 0 <= ci_D[1] or ci_share is None:
        return NO_SPLIT
    if ci_share[0] > MID + allow:
        return IN_M
    if ci_share[1] < MID - allow:
        return IN_V
    if ci_share[0] > MID:
        return IN_M_NOISE
    if ci_share[1] < MID:
        return IN_V_NOISE
    return BOTH


def allowance(gap: float, D: float) -> float:
    """share_m's re-run allowance: |S_FF(re-run) − S_FF((s3f))| / |D| (design, "Amended 2026-12-17"). One re-run of
    one cell; Δm weighs four cells by ½, so with independent noise of sd σ per cell sd(Δm) = σ ≈ |gap| / √2; taking
    |gap| is conservative by √2 and also covers the old trainer's code."""
    if not np.isfinite(gap) or D == 0:
        raise C8ps3tRefused(f"allowance from gap {gap}, D {D}")
    return abs(gap) / abs(D)


def summarise(sFF, sFG, sGF, sGG, sE, gap: Optional[float] = None) -> dict:
    """Means, CIs (5000 draws over items, seed 0, the same draws for every quantity), share_m = Δm / D as a ratio of
    means on each draw, the wording, and the design's besides. ``gap``, the diagonal re-run's mean S_FF minus
    (s3f)'s, sets the wording's allowance; None reads with none (the rule as first written)."""
    arrs = [np.asarray(x, float) for x in (sFF, sFG, sGF, sGG, sE)]
    if len({a.shape for a in arrs}) != 1 or arrs[0].ndim != 1 or not len(arrs[0]):
        raise C8ps3tRefused(f"S per item: shapes {[a.shape for a in arrs]}")
    sFF, sFG, sGF, sGG, sE = arrs
    c = cells(sFF, sFG, sGF, sGG)
    idx = rv.boot_idx(len(sFF))
    D, dm = float(c["D"].mean()), float(c["dm"].mean())
    Db, dmb = c["D"][idx].mean(axis=1), c["dm"][idx].mean(axis=1)
    ci_D = rv.ci_of(c["D"], idx)
    # the ratio is defined on a draw only where D's mean is non-zero; a CI of D crossing 0 reads "no split" first
    ci_share = None if (Db == 0).any() or ci_D[0] <= 0 <= ci_D[1] else \
        [float(np.percentile(dmb / Db, 2.5)), float(np.percentile(dmb / Db, 97.5))]
    SE = float(sE.mean())
    allow = 0.0 if gap is None or D == 0 else allowance(gap, D)
    return {"S": {k: float(v.mean()) for k, v in (("FF", sFF), ("FG", sFG), ("GF", sGF), ("GG", sGG))},
            "ci_S": {k: rv.ci_of(v, idx) for k, v in (("FF", sFF), ("FG", sFG), ("GF", sGF), ("GG", sGG))},
            "S_E": SE, "S_over_S_E": {k: float(v.mean()) / SE for k, v in (("FF", sFF), ("FG", sFG), ("GF", sGF),
                                                                           ("GG", sGG))},
            "D": D, "ci_D": ci_D, "dm": dm, "ci_dm": rv.ci_of(c["dm"], idx),
            "dv": float(c["dv"].mean()), "ci_dv": rv.ci_of(c["dv"], idx),
            "I": float(c["I"].mean()), "ci_I": rv.ci_of(c["I"], idx),
            "share_m": dm / D if D != 0 else None, "ci_share_m": ci_share,
            "rerun_gap": gap, "allowance": allow, "wording": describe(ci_D, ci_share, allow)}


# ---------------------------------------------------------------- checks

def check(run: str) -> dict:
    """A run against its table and sources: done, not refused, readable at 256 and S's states, its meta.json's
    fields, the mix exact, the sources' digests the design's, the trainer's code, lr exactly the table's at every
    logged update, its step-256 weights A0's file bit for bit, and its control sharing its start bytes and first loss
    and differing at 352."""
    from core import train_guard as tg
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8pop_twin as tw
    from trackC_writeup import c8ps1e as se
    if run not in RUNS + RERUN:
        raise C8ps3tRefused(f"run {run}")
    b = ROOTS[run]
    if run in RERUN:
        got = json.loads((b / tu.WRAPPER).read_text()) if (b / tu.WRAPPER).exists() else None
        if got != {"c8ps3u_train": tu.code_sha()}:
            raise C8ps3tRefused(f"{run} was not started by this c8ps3u_train: {got}")
    if tg.refusal(b) is not None:
        raise C8ps3tRefused(f"{run} was refused: {tg.refusal(b)}")
    if not (b / "done.json").exists():
        raise C8ps3tRefused(f"{run} has no done.json")
    for s in (tt.EARLY,) + STATES:
        tg.check_readable(b, s)
    m = json.loads((b / "meta.json").read_text())
    mx, src = m.get("mix") or {}, m.get("sources") or {}
    m_name, v_name, _ = tt.RUNS[run]
    if m.get("seed_order") != tt.SEED_ORDER or m.get("perm_sha256") != "f35f66d80f48" \
            or m.get("m_source") != m_name or m.get("v_source") != v_name or m.get("high") != list(tt.high(run)) \
            or m.get("from") != tt.EARLY or m.get("until") != tt.UNTIL \
            or not (mx.get("weights_bit_equal") and mx.get("moments_bit_equal")) or mx.get("opt_step") != [tt.EARLY] \
            or mx.get("foreign_half") != "m" \
            or src.get("m", {}).get("name") != m_name or src.get("v", {}).get("name") != v_name \
            or not str(src.get("m", {}).get("sha256", "")).startswith(tt.SOURCES[m_name][1]) \
            or not str(src.get("v", {}).get("sha256", "")).startswith(tt.SOURCES[v_name][1]):
        raise C8ps3tRefused(f"{run}'s meta.json does not match its table: {json.dumps(m)[:500]}")
    if m.get("code") != tt.codes():
        raise C8ps3tRefused(f"{run} was trained by other code: {m.get('code')}")
    lg = se._log(b)
    if sorted(lg) != list(range(tt.EARLY + 1, tt.UNTIL + 1)):
        raise C8ps3tRefused(f"{run}'s log covers {min(lg)}–{max(lg)} ({len(lg)} updates)")
    bad = [s for s in lg if not np.isclose(lg[s]["lr"], tt.rate(run, s) * cp.PEAK, rtol=1e-9, atol=0)]
    if bad:
        raise C8ps3tRefused(f"{run}: lr off its table at {bad[:5]}")
    from safetensors.numpy import load_file
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_train as pt
    a0 = pt._sd(ct.ckpt_dir(pt.C4_ROOT, "A0", tt.EARLY))
    got = load_file(str(b / "ckpt" / f"step{tt.EARLY}" / "model.safetensors"))
    res = {"run": run, "updates": len(lg), "mix": mx, "sources": src,
           "start": rm.same_tensors(a0, got, f"{run}'s step {tt.EARLY}")}
    ctl = CONTROL.get(run)
    if ctl is not None:
        lc = se._log(ROOTS[ctl])
        d0 = abs(lg[tt.EARLY + 1]["loss"] - lc[tt.EARLY + 1]["loss"])
        same0 = rv._same_bytes(b / "ckpt" / f"step{tt.EARLY}", ROOTS[ctl] / "ckpt" / f"step{tt.EARLY}")
        differ = not rv._same_bytes(b / "ckpt" / f"step{STATES[-1]}", ROOTS[ctl] / "ckpt" / f"step{STATES[-1]}")
        if d0 > tw.LOSS0_TOL or not same0 or not differ:
            raise C8ps3tRefused(f"{run} against {ctl}: first loss differs by {d0:.2e}, start shared {same0}, "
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
        raise C8ps3tRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def arm_records(a) -> int:
    """(p)'s and (n2)'s producer unchanged, at the run's four S states."""
    from core import library
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn2 as n2
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    from trackC_writeup import c8pp as pp
    run = a.run
    if run not in RUNS + RERUN:
        raise C8ps3tRefused(f"arm-records needs --run {'|'.join(RUNS + RERUN)}")
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT / "arm").resolve():
        raise C8ps3tRefused(f"--out {out} is not {s1.DATA / OUT / 'arm'}")
    pp._ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ps3tRefused("the library's val prefix is not the one U1c read")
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
                print(f"first record populated: {run} {s} {it.key} n {rec['n']} e1c[0] {rec['e1c'][0]:.6f}", flush=True)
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


def diag_items(cell: str, n: int, tau=s1.BAR_TAU) -> list:
    """S_FF or S_GG per item at τ from (s3f)'s or (s3g)'s read record, its full sha256 pinned."""
    rel, sha, key = DIAG[cell]
    p = s1.DATA / rel
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != sha:
        raise C8ps3tRefused(f"{p}: sha256 {got[:12]}, pinned {sha[:12]}")
    r = json.loads(p.read_text())
    x = r["S"][key][str(tau) if str(tau) in r["S"][key] else f"{tau}"]
    if len(x) != n or float(r.get("tau")) != float(tau) or r.get("k") != n:
        raise C8ps3tRefused(f"{rel}: {len(x)} items at τ {r.get('tau')}, k {r.get('k')}; want {n}")
    return x


def _logs_beside() -> dict:
    from trackC_writeup import c8ps1e as se
    from trackC_writeup import c8ps3f_train as tf
    from trackC_writeup import c8ps3g_train as tg3
    out = {}
    roots = [(r, ROOTS[r]) for r in RUNS + RERUN] + [("XF_3", tf.ROOT / "XF_3"), ("XG_3", tg3.ROOT / "XG_3"),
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
    from core.records import write_record
    from trackC_writeup import c8pn2 as n2
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT).resolve():
        raise C8ps3tRefused(f"--out {out} is not {s1.DATA / OUT}")
    from core import library
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ps3tRefused("the library's val prefix is not the one U1c read (the diagonal is paired by position)")
    chk = {r: check(r) for r in RUNS + RERUN}
    items = n2._items()
    cal = rv.calibration(items)
    if not all(cal["checks"].values()):
        raise C8ps3tRefused(f"calibration failed: {cal['checks']}")
    c = {r: counts(r, items) for r in RUNS + RERUN}
    sFG, sGF = rv.s_of(c["XFG_3"], c["XFG0_3"]), rv.s_of(c["XGF_3"], c["XGF0_3"])
    t = s1.BAR_TAU
    sFF, sGG = diag_items("FF", len(items)), diag_items("GG", len(items))
    sFFr = rv.s_of(c["XFF_3"], c["XFF0_3"])
    gap = float(np.mean(sFFr[t]) - np.mean(sFF))
    summ = summarise(sFF, sFG[t], sGF[t], sGG, cal["SE"][t], gap=gap)
    idx = rv.boot_idx(len(items))
    own = {r: rv.s_of(c[r], cal["twin_early"]) for r in ("XFG0_3", "XGF0_3")}
    beside = {
        "S_all_taus": {"FG": {k: float(np.mean(v)) for k, v in sFG.items()},
                       "GF": {k: float(np.mean(v)) for k, v in sGF.items()}},
        "swap_own_excess": {f"{r}_minus_BK3": {"mean": float(np.mean(own[r][t])), "ci": rv.ci_of(own[r][t], idx)}
                            for r in own},
        "per_state": {r: {"states": list(STATES), "mean_count": np.asarray(c[r][t]).mean(axis=0).tolist()} for r in RUNS + RERUN},
        "logs": _logs_beside(),
        "rerun": {"S_FF_rerun": float(np.mean(sFFr[t])), "S_FF_s3f": float(np.mean(sFF)), "gap": gap,
                  "ci_gap": rv.ci_of(np.asarray(sFFr[t], float) - np.asarray(sFF, float), idx),
                  "S_FF_rerun_all_taus": {k: float(np.mean(v)) for k, v in sFFr.items()},
                  "with_code_matched_diag": summarise(sFFr[t], sFG[t], sGF[t], sGG, cal["SE"][t])},
    }
    body = {"design": DESIGN, "code": code_sha(), "tau": t, "split": "val", "k": len(items),
            "checks": {r: {k: v for k, v in chk[r].items() if k != "sources"} for r in RUNS + RERUN},
            "sources": {r: chk[r]["sources"] for r in CONTROL}, "diag": {k: v[:2] for k, v in DIAG.items()},
            "calibration": cal["checks"], "S_E_cal": cal["S_E"],
            "summary": summ, "S": {"FG": sFG, "GF": sGF, "FF_rerun": sFFr}, "beside": beside}
    write_record(out / "read.json", body, require=(("summary", "ci_D"), ("summary", "ci_dm")),
                 allow_constant={"checks": "identical starts give equal first losses", "calibration": "booleans",
                                 "sources": "digests", "diag": "pinned paths and digests",
                                 "summary/ci_D": "every item's D equal gives a zero-width CI, a valid answer",
                                 "summary/ci_dm": "every item's dm equal gives a zero-width CI, a valid answer"})
    print(json.dumps({k: summ[k] for k in ("S", "S_over_S_E", "D", "ci_D", "share_m", "ci_share_m", "I", "ci_I",
                                           "rerun_gap", "allowance", "wording")}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="c8ps3t")
    ap.add_argument("cmd", choices=("check", "arm-records", "read"))
    ap.add_argument("--run", choices=RUNS + RERUN)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        check(a.run)
        return 0
    return {"arm-records": arm_records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
