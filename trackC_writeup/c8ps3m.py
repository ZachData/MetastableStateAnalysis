"""
trackC_writeup/c8ps3m.py — C8′ (s3m): m against v (`design-C8ps3m.md`, Blocked 232 (b), read as description).
The four runs (``c8ps3m_train.py``) are checked against their table and sources, recorded by (n2)'s producer unchanged
at S's four states, and read as S_M = S(XM − XM0) and S_V = S(XV − XV0) at 288–352 by `c8ps1`'s count. The
calibration is (s3v)'s (`c8ps3v.calibration`, unchanged); XA's per-item S is read from (s3v)'s pinned record.
``describe`` is the design's wording table, pure (tested in `tests/test_trackC_c8ps3m.py`).

    export METS_DATA=/run/media/system/WDS_500/Mets/data; O="$METS_DATA/trackC/c8p/2026-12-15-s3m"
    python -m trackC_writeup.c8ps3m check --run XM_3                        # CPU
    python -m trackC_writeup.c8ps3m arm-records --run XM_3 --out "$O/arm"   # ≈ 4 GPU-min
    python -m trackC_writeup.c8ps3m read --out "$O"                         # CPU
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps3m_train as tm
from trackC_writeup import c8ps3v as rv

DESIGN = "trackC_writeup/design-C8ps3m.md"
RUNS = tuple(tm.RUNS)
ROOTS = {r: tm.ROOT / r for r in RUNS}
OUT = "trackC/c8p/2026-12-15-s3m"
FRESH = "trackC/c8p/2026-12-31-s3m"   # a re-read with its input set recorded (12-31); OUT stays the pinned record
STATES = s1.STATES                                # 288, 304, 320, 352
S3V_READ = ("trackC/c8p/2026-12-09-s3v/read.json", "c306b89b8935")   # XA's per-item S (S["A"])
CARRY, NONE = 2.50, 0.50                          # placed ((s3v)'s bars, 0.5 and 0.1 of S_E 5.00), as words only
FIRST_M, SECOND_V, EACH, INTERACTION, GRADED = (
    "the pairing is in the first moment", "the pairing is in the second moment",
    "each moment must be 256's", "only the whole state's swap removes it (an interaction)", "graded")


class C8ps3mRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8ps3m.py", "trackC_writeup/c8ps3m_train.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- the wording (pure)

def describe(SM: float, SV: float) -> str:
    """The design's table, first match wins (description: no label is registered)."""
    if SM <= NONE and SV >= CARRY:
        return FIRST_M
    if SM >= CARRY and SV <= NONE:
        return SECOND_V
    if SM <= NONE and SV <= NONE:
        return EACH
    if SM >= CARRY and SV >= CARRY:
        return INTERACTION
    return GRADED


def ratio_ci(a: Sequence[float], b: Sequence[float], idx: np.ndarray):
    """95 % percentile CI of mean(a) / mean(b) over the shared draws; None when a draw's mean(b) is not positive
    (the ratio is then undefined, and the wording table does not use it)."""
    ma, mb = np.asarray(a, float)[idx].mean(axis=1), np.asarray(b, float)[idx].mean(axis=1)
    if (mb <= 0).any():
        return None
    r = ma / mb
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def summarise(sM: Sequence[float], sV: Sequence[float], sE: Sequence[float], sA: Sequence[float]) -> dict:
    """Point means, CIs (5000 draws over items, seed 0, the same draws for every quantity), the wording, its
    corners, and the paired differences the design sets beside."""
    sM, sV, sE, sA = (np.asarray(x, float) for x in (sM, sV, sE, sA))
    if not (sM.shape == sV.shape == sE.shape == sA.shape) or sM.ndim != 1 or not len(sM):
        raise C8ps3mRefused(f"S per item: shapes {sM.shape}, {sV.shape}, {sE.shape}, {sA.shape}")
    idx = rv.boot_idx(len(sM))
    SM, SV, SE, SA = (float(x.mean()) for x in (sM, sV, sE, sA))
    cM, cV = rv.ci_of(sM, idx), rv.ci_of(sV, idx)
    corners = sorted({describe(a, b) for a in cM for b in cV})
    pair = {name: {"mean": float((a - b).mean()), "ci": rv.ci_of(a - b, idx)}
            for name, a, b in (("M_minus_V", sM, sV), ("M_minus_E", sM, sE), ("M_minus_A", sM, sA),
                               ("V_minus_E", sV, sE), ("V_minus_A", sV, sA))}
    dM, dV = abs(SM - SA), abs(SV - SA)
    return {"S_M": SM, "S_V": SV, "S_E": SE, "S_A": SA, "ci_S_M": cM, "ci_S_V": cV,
            "S_M_over_S_E": SM / SE, "S_V_over_S_E": SV / SE,
            # the design's "graded" row: the ratios' CIs on the same draws, and which mean is nearer S_A (CodeRabbit
            # on #484, before any read)
            "ci_S_M_over_S_E": ratio_ci(sM, sE, idx), "ci_S_V_over_S_E": ratio_ci(sV, sE, idx),
            "nearer_S_A": "tie" if dM == dV else ("S_M" if dM < dV else "S_V"),
            "wording": describe(SM, SV),
            "corner_wordings": corners, "same_at_every_corner": len(corners) == 1, "paired": pair,
            "additive": {"S_M_plus_S_V": SM + SV, "S_E_plus_S_A": SE + SA}}


# ---------------------------------------------------------------- checks

def _meta(run: str) -> dict:
    return json.loads((ROOTS[run] / "meta.json").read_text())


def check_a0_256(run: str) -> dict:
    """The run's saved step-256 weights equal A0's step-256 file bit for bit, every tensor of the file (the trainer's
    own check compared the model with a copy of itself: `/challenge-pr` on #484, finding 6)."""
    from safetensors.numpy import load_file
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_train as pt
    src = pt._sd(ct.ckpt_dir(pt.C4_ROOT, "A0", tm.EARLY))
    got = load_file(str(ROOTS[run] / "ckpt" / f"step{tm.EARLY}" / "model.safetensors"))
    return same_tensors(src, got, f"{run}'s step {tm.EARLY}")


def same_tensors(src: Mapping, got: Mapping, what: str) -> dict:
    """Every tensor of ``src`` is in ``got`` with the same dtype, shape and bytes; refuses otherwise."""
    missing = [k for k in src if k not in got]
    bad = [k for k in src if k in got and (np.asarray(got[k]).dtype != np.asarray(src[k]).dtype
                                           or np.asarray(got[k]).shape != np.asarray(src[k]).shape
                                           or not np.array_equal(np.asarray(got[k]), np.asarray(src[k])))]
    if missing or bad or not src:
        raise C8ps3mRefused(f"{what} is not A0's 256: missing {missing[:3]}, differing {bad[:3]}")
    return {"a0_256_bit_equal": True, "n_tensors": len(src)}


def check(run: str) -> dict:
    """A run against its table and sources: done, not refused, its meta.json's fields, the mix exact, the sources'
    digests the design's, the trainer's code, lr exactly the table's at every logged update, and its control sharing
    its start bytes and first loss and differing at 352."""
    from core import train_guard as tg
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8pop_twin as tw
    from trackC_writeup import c8ps1e as se
    if run not in RUNS:
        raise C8ps3mRefused(f"run {run}")
    b = ROOTS[run]
    if tg.refusal(b) is not None:
        raise C8ps3mRefused(f"{run} was refused: {tg.refusal(b)}")
    if not (b / "done.json").exists():
        raise C8ps3mRefused(f"{run} has no done.json")
    for s in (tm.EARLY,) + STATES:
        tg.check_readable(b, s)
    m = _meta(run)
    mx, src = m.get("mix") or {}, m.get("sources") or {}
    if m.get("seed_order") != tm.SEED_ORDER or m.get("perm_sha256") != "f35f66d80f48" \
            or m.get("foreign_half") != tm.RUNS[run][0] or m.get("high") != list(tm.high(run)) \
            or m.get("from") != tm.EARLY or m.get("until") != tm.UNTIL \
            or not (mx.get("weights_bit_equal") and mx.get("moments_bit_equal")) or mx.get("opt_step") != [tm.EARLY] \
            or mx.get("foreign_half") != tm.RUNS[run][0] \
            or not str(src.get("foreign_sha256", "")).startswith(tm.FOREIGN_SHA) \
            or not str(src.get("own_sha256", "")).startswith(tm.OWN_SHA):
        raise C8ps3mRefused(f"{run}'s meta.json does not match its table: {json.dumps(m)[:500]}")
    if m.get("code") != tm.codes():
        raise C8ps3mRefused(f"{run} was trained by other code: {m.get('code')}")
    lg = se._log(b)
    if sorted(lg) != list(range(tm.EARLY + 1, tm.UNTIL + 1)):
        raise C8ps3mRefused(f"{run}'s log covers {min(lg)}–{max(lg)} ({len(lg)} updates)")
    bad = [s for s in lg if not np.isclose(lg[s]["lr"], tm.rate(run, s) * cp.PEAK, rtol=1e-9, atol=0)]
    if bad:
        raise C8ps3mRefused(f"{run}: lr off its table at {bad[:5]}")
    res = {"run": run, "updates": len(lg), "mix": mx, "sources": src, "start": check_a0_256(run)}
    ctl = tm.CONTROL.get(run)
    if ctl is not None:
        lc = se._log(ROOTS[ctl])
        d0 = abs(lg[tm.EARLY + 1]["loss"] - lc[tm.EARLY + 1]["loss"])
        same0 = rv._same_bytes(b / "ckpt" / f"step{tm.EARLY}", ROOTS[ctl] / "ckpt" / f"step{tm.EARLY}")
        differ = not rv._same_bytes(b / "ckpt" / f"step{STATES[-1]}", ROOTS[ctl] / "ckpt" / f"step{STATES[-1]}")
        if d0 > tw.LOSS0_TOL or not same0 or not differ:
            raise C8ps3mRefused(f"{run} against {ctl}: first loss differs by {d0:.2e}, start shared {same0}, "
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
        raise C8ps3mRefused(f"{f}: made under other code or producers, from another checkpoint or item")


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
        raise C8ps3mRefused(f"arm-records needs --run {'|'.join(RUNS)}")
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT / "arm").resolve():
        raise C8ps3mRefused(f"--out {out} is not {s1.DATA / OUT / 'arm'}")
    pp._ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ps3mRefused("the library's val prefix is not the one U1c read")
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


def xa_items(n: int) -> list:
    """XA's per-item S at τ from (s3v)'s pinned read record."""
    from trackC_writeup import c8po as co
    r = co._pinned(*S3V_READ)
    x = r["S"]["A"][s1.BAR_TAU]
    if len(x) != n or r.get("tau") != s1.BAR_TAU or r.get("k") != n:
        raise C8ps3mRefused(f"(s3v)'s S_A: {len(x)} items at τ {r.get('tau')}, k {r.get('k')}; want {n}")
    return x


def _logs_beside() -> dict:
    from trackC_writeup import c8ps1e as se
    out = {}
    for x, root in [(r, ROOTS[r]) for r in RUNS] + [(k, rv.ROOTS[k]) for k in ("XA_3", "XA0_3", rv.E, rv.TWIN)]:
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
    if out not in ((s1.DATA / OUT).resolve(), (s1.DATA / FRESH).resolve()):
        raise C8ps3mRefused(f"--out {out} is neither {s1.DATA / OUT} nor {s1.DATA / FRESH}")
    if (out / "read.json").exists():   # the pinned record, or an earlier re-read: never written over
        raise C8ps3mRefused(f"{out / 'read.json'} exists; later units pin it by sha256. Move it aside by hand")
    from trackC_writeup.c8ps3p import inputs
    chk = {r: check(r) for r in RUNS}
    items = n2._items()
    cal = rv.calibration(items)
    if not all(cal["checks"].values()):
        raise C8ps3mRefused(f"calibration failed: {cal['checks']}")
    c = {r: counts(r, items) for r in RUNS}
    sM, sV = rv.s_of(c["XM_3"], c["XM0_3"]), rv.s_of(c["XV_3"], c["XV0_3"])
    t = s1.BAR_TAU
    summ = summarise(sM[t], sV[t], cal["SE"][t], xa_items(len(items)))
    idx = rv.boot_idx(len(items))
    own_M, own_V = rv.s_of(c["XM0_3"], cal["twin_early"]), rv.s_of(c["XV0_3"], cal["twin_early"])
    beside = {
        "S_all_taus": {"M": {k: float(np.mean(v)) for k, v in sM.items()}, "V": {k: float(np.mean(v)) for k, v in sV.items()}},
        "swap_own_excess": {"XM0_minus_BK3": float(np.mean(own_M[t])), "ci_M": rv.ci_of(own_M[t], idx),
                            "XV0_minus_BK3": float(np.mean(own_V[t])), "ci_V": rv.ci_of(own_V[t], idx)},
        "per_state": {r: {"states": list(STATES), "mean_count": np.asarray(c[r][t]).mean(axis=0).tolist()} for r in RUNS},
        "frac_items_pos": {"M": float((np.asarray(sM[t]) > 0).mean()), "V": float((np.asarray(sV[t]) > 0).mean())},
        "logs": _logs_beside(),
    }
    body = {"design": DESIGN, "code": code_sha(), "inputs": inputs(items), "tau": t, "split": "val", "k": len(items),
            "checks": {r: {k: v for k, v in chk[r].items() if k != "sources"} for r in RUNS},
            "sources": chk["XM_3"]["sources"], "calibration": cal["checks"], "S_E_cal": cal["S_E"],
            "summary": summ, "S": {"M": sM, "V": sV}, "beside": beside}
    write_record(out / "read.json", body, require=(("summary", "ci_S_M"), ("summary", "ci_S_V")),
                 allow_constant={"checks": "identical starts give equal first losses", "calibration": "booleans",
                                 "sources": "two digests",
                                 # a null is a valid answer: every item's S equal (e.g. all 0) gives a zero-width CI
                                 # (CodeRabbit on #484, before any read)
                                 "summary/ci_S_M": "every item's S_M equal gives a zero-width CI, a valid answer",
                                 "summary/ci_S_V": "every item's S_V equal gives a zero-width CI, a valid answer"})
    print(json.dumps({k: summ[k] for k in ("S_M", "S_V", "ci_S_M", "ci_S_V", "wording", "corner_wordings")}
                     | {"M_minus_V": summ["paired"]["M_minus_V"], "S_E": summ["S_E"], "S_A": summ["S_A"]}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="c8ps3m")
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
