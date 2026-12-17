"""
trackC_writeup/c8ps3p.py — C8′ (s3p): which part of m (`design-C8ps3p.md`, EXTENDED_STATE X6b, read as description).
The four runs (``c8ps3p_train.py``) are checked against their table and sources, recorded by (n2)'s producer unchanged
at S's four states, and read as S_a = S(XMa − XMa0) and S_l = S(XMl − XMl0) at 288–352 by `c8ps1`'s count. The
calibration is (s3v)'s (`c8ps3v.calibration`, unchanged); (s3m)'s whole-m S_M per item is read from its pinned record.
``describe`` is the design's wording table, pure (tested in `tests/test_trackC_c8ps3p.py`).

    export METS_DATA=/run/media/system/WDS_500/Mets/data; O="$METS_DATA/trackC/c8p/2026-12-16-s3p"
    python -m trackC_writeup.c8ps3p check --run XMa_3                        # CPU
    python -m trackC_writeup.c8ps3p arm-records --run XMa_3 --out "$O/arm"   # ≈ 4 GPU-min
    python -m trackC_writeup.c8ps3p read --out "$O"                          # CPU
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
from trackC_writeup import c8ps3m as cm
from trackC_writeup import c8ps3p_train as tp
from trackC_writeup import c8ps3v as rv

DESIGN = "trackC_writeup/design-C8ps3p.md"
RUNS = tuple(tp.RUNS)
ROOTS = {r: tp.ROOT / r for r in RUNS}
OUT = "trackC/c8p/2026-12-16-s3p"
STATES = s1.STATES                                # 288, 304, 320, 352
S3M_READ = ("trackC/c8p/2026-12-15-s3m/read.json", "f1e7573e2fbe")   # (s3m)'s per-item S_M (whole m swapped)
CARRY, NONE = cm.CARRY, cm.NONE                  # 2.50, 0.50: (s3v)'s placed bars
ATTN, MLP, EITHER, NEITHER, GRADED = (
    "attention's m carries the pairing: its swap alone removes the excess, the MLPs' does not",
    "the MLPs' m carries the pairing",
    "either group's swap removes it: both groups' m must be 256's",
    "neither group's swap alone removes it: the pairing needs m across groups, or the unswapped 'other' tensors",
    "graded")


class C8ps3pRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8ps3p.py", "trackC_writeup/c8ps3p_train.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def group_helper_sha() -> str:
    """The group helper's digest (`c8ps3f_beside.py`), recorded beside the read: the trainers' ``codes()`` do not
    cover it (CodeRabbit on #485 round 3; the trainers are not edited, their hashes are in every run's meta.json)."""
    return hashlib.sha256((REPO / "trackC_writeup/c8ps3f_beside.py").read_bytes()).hexdigest()[:12]


def names_ok(names, group: str) -> bool:
    """Every recorded swapped name belongs to ``group`` by name, none twice, and the count is the group's: the
    intervention is bound to parameter names, not only to optimiser indices and a count (pure; tested)."""
    from trackC_writeup import c8ps3f_beside as fb
    names = list(names or [])
    return len(names) == len(set(names)) == tp.GROUP_COUNTS[group] and all(fb.group_of_name(n) == group for n in names)


def model_names(group: str) -> set:
    """The pinned model's parameter names in ``group`` (CPU build, cached): a recorded name must be one of these, not
    only classify into the group (CodeRabbit on #486: a typo'd or non-existent layer's name classifies as well)."""
    cache = model_names.__dict__.setdefault("cache", {})
    if not cache:
        import torch
        from trackC_writeup import c4_train as ct
        from trackC_writeup import c8ps3f_beside as fb
        model = ct.build(torch.device("cpu"))
        for n in fb.optimizer_names(model, ct.make_opt(model)):
            cache.setdefault(fb.group_of_name(n), set()).add(n)
    return cache.get(group, set())


def inputs(items) -> dict:
    """The read's exact input set: the library's val prefix hash, the ordered item keys and their sha256 (S's arrays
    are positional over these), and the environment (CodeRabbit on #485 round 4; CLAUDE.md "Name the input")."""
    import platform
    from core import library
    from trackC_writeup import c8pn_rules as rn
    import torch
    return {"library": {"split": "val", "k": rn.K, "library_hash": library.library_hash("val", rn.K)},
            "items": [[it.key, it.sha256] for it in items],
            "env": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                    "METS_DATA": str(s1.DATA), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}}


# ---------------------------------------------------------------- the wording (pure)

def describe(Sa: float, Sl: float) -> str:
    """The design's table, first match wins (description: no label is registered)."""
    if Sa <= NONE and Sl >= CARRY:
        return ATTN
    if Sa >= CARRY and Sl <= NONE:
        return MLP
    if Sa <= NONE and Sl <= NONE:
        return EITHER
    if Sa >= CARRY and Sl >= CARRY:
        return NEITHER
    return GRADED


def summarise(sa: Sequence[float], sl: Sequence[float], sE: Sequence[float], sM: Sequence[float]) -> dict:
    """Point means, CIs (5000 draws over items, seed 0, the same draws for every quantity), the wording, its
    corners, the ratios to S_E with CIs, which mean is nearer S_M, and the paired differences beside."""
    sa, sl, sE, sM = (np.asarray(x, float) for x in (sa, sl, sE, sM))
    if not (sa.shape == sl.shape == sE.shape == sM.shape) or sa.ndim != 1 or not len(sa):
        raise C8ps3pRefused(f"S per item: shapes {sa.shape}, {sl.shape}, {sE.shape}, {sM.shape}")
    idx = rv.boot_idx(len(sa))
    Sa, Sl, SE, SM = (float(x.mean()) for x in (sa, sl, sE, sM))
    ca, cl = rv.ci_of(sa, idx), rv.ci_of(sl, idx)
    corners = sorted({describe(a, b) for a in ca for b in cl})
    pair = {name: {"mean": float((a - b).mean()), "ci": rv.ci_of(a - b, idx)}
            for name, a, b in (("a_minus_l", sa, sl), ("a_minus_M", sa, sM), ("l_minus_M", sl, sM))}
    da, dl = abs(Sa - SM), abs(Sl - SM)
    return {"S_a": Sa, "S_l": Sl, "S_E": SE, "S_M": SM, "ci_S_a": ca, "ci_S_l": cl,
            "S_a_over_S_E": Sa / SE, "S_l_over_S_E": Sl / SE,
            "ci_S_a_over_S_E": cm.ratio_ci(sa, sE, idx), "ci_S_l_over_S_E": cm.ratio_ci(sl, sE, idx),
            "nearer_S_M": "tie" if da == dl else ("S_a" if da < dl else "S_l"),
            "wording": describe(Sa, Sl), "corner_wordings": corners, "same_at_every_corner": len(corners) == 1,
            "paired": pair}


# ---------------------------------------------------------------- checks

def _meta(run: str) -> dict:
    return json.loads((ROOTS[run] / "meta.json").read_text())


def check_a0_256(run: str) -> dict:
    """The run's saved step-256 weights equal A0's step-256 file bit for bit (independent of the trainer's check)."""
    from safetensors.numpy import load_file
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_train as pt
    src = pt._sd(ct.ckpt_dir(pt.C4_ROOT, "A0", tp.EARLY))
    got = load_file(str(ROOTS[run] / "ckpt" / f"step{tp.EARLY}" / "model.safetensors"))
    return cm.same_tensors(src, got, f"{run}'s step {tp.EARLY}")


def check(run: str) -> dict:
    """A run against its table and sources: done, not refused, its meta.json's fields (the group and its count), the
    mix exact, the sources' digests, the trainer's code, lr exactly the table's at every logged update, and its
    control sharing its start bytes and first loss and differing at 352."""
    from core import train_guard as tg
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8pop_twin as tw
    from trackC_writeup import c8ps1e as se
    if run not in RUNS:
        raise C8ps3pRefused(f"run {run}")
    b = ROOTS[run]
    if tg.refusal(b) is not None:
        raise C8ps3pRefused(f"{run} was refused: {tg.refusal(b)}")
    if not (b / "done.json").exists():
        raise C8ps3pRefused(f"{run} has no done.json")
    for s in (tp.EARLY,) + STATES:
        tg.check_readable(b, s)
    m = _meta(run)
    mx, src = m.get("mix") or {}, m.get("sources") or {}
    grp = tp.RUNS[run][0]
    if m.get("seed_order") != tp.SEED_ORDER or m.get("perm_sha256") != "f35f66d80f48" \
            or m.get("foreign_group") != grp or m.get("high") != list(tp.high(run)) \
            or m.get("from") != tp.EARLY or m.get("until") != tp.UNTIL \
            or not (mx.get("weights_bit_equal") and mx.get("moments_bit_equal")) or mx.get("opt_step") != [tp.EARLY] \
            or mx.get("foreign_group") != grp or mx.get("n_swapped") != tp.GROUP_COUNTS[grp] \
            or len(m.get("swapped_names") or []) != tp.GROUP_COUNTS[grp] \
            or not str(src.get("foreign_sha256", "")).startswith(tp.FOREIGN_SHA) \
            or not str(src.get("own_sha256", "")).startswith(tp.OWN_SHA):
        raise C8ps3pRefused(f"{run}'s meta.json does not match its table: {json.dumps(m)[:500]}")
    if m.get("code") != tp.codes():
        raise C8ps3pRefused(f"{run} was trained by other code: {m.get('code')}")
    if not names_ok(m.get("swapped_names"), grp) or set(m["swapped_names"]) != model_names(grp):
        raise C8ps3pRefused(f"{run}: the swapped names are not the {grp} group's")
    lg = se._log(b)
    if sorted(lg) != list(range(tp.EARLY + 1, tp.UNTIL + 1)):
        raise C8ps3pRefused(f"{run}'s log covers {min(lg)}–{max(lg)} ({len(lg)} updates)")
    bad = [s for s in lg if not np.isclose(lg[s]["lr"], tp.rate(run, s) * cp.PEAK, rtol=1e-9, atol=0)]
    if bad:
        raise C8ps3pRefused(f"{run}: lr off its table at {bad[:5]}")
    res = {"run": run, "updates": len(lg), "mix": mx, "sources": src, "start": check_a0_256(run),
           "m_share": m.get("m_share")}
    ctl = tp.CONTROL.get(run)
    if ctl is not None:
        lc = se._log(ROOTS[ctl])
        d0 = abs(lg[tp.EARLY + 1]["loss"] - lc[tp.EARLY + 1]["loss"])
        same0 = rv._same_bytes(b / "ckpt" / f"step{tp.EARLY}", ROOTS[ctl] / "ckpt" / f"step{tp.EARLY}")
        differ = not rv._same_bytes(b / "ckpt" / f"step{STATES[-1]}", ROOTS[ctl] / "ckpt" / f"step{STATES[-1]}")
        if d0 > tw.LOSS0_TOL or not same0 or not differ:
            raise C8ps3pRefused(f"{run} against {ctl}: first loss differs by {d0:.2e}, start shared {same0}, "
                                f"end differs {differ}")
        res.update(control=ctl, first_loss_diff=d0, start_shared=same0, end_differs=differ)
    print(json.dumps({"check": "pass", **{k: v for k, v in res.items() if k not in ("sources", "m_share")}}))
    return res


# ---------------------------------------------------------------- records

def _check_rec(r: dict, run: str, s: int, item_sha: str, f: Path) -> None:
    from trackC_writeup import c8pn2 as n2
    if r.get("code") != n2.code_sha() or r.get("deps") != n2.deps() or r.get("arm") != run \
            or r.get("step") != s or r.get("item_sha") != item_sha \
            or Path(r.get("source", "")).resolve() != (ROOTS[run] / "ckpt" / f"step{s}").resolve():
        raise C8ps3pRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def arm_records(a) -> int:
    """(p)'s and (n2)'s producer unchanged, at the run's four S states."""
    from core import library
    from trackC_writeup import c8pm as cmod
    from trackC_writeup import c8pn2 as n2
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    from trackC_writeup import c8pp as pp
    run = a.run
    if run not in RUNS:
        raise C8ps3pRefused(f"arm-records needs --run {'|'.join(RUNS)}")
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT / "arm").resolve():
        raise C8ps3pRefused(f"--out {out} is not {s1.DATA / OUT / 'arm'}")
    pp._ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ps3pRefused("the library's val prefix is not the one U1c read")
    check(run)
    items = n2._items()
    torch, device, tok, cr = cmod._setup()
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


def xm_items(n: int) -> list:
    """(s3m)'s per-item S_M (whole m swapped) at τ from its pinned read record."""
    from trackC_writeup import c8po as co
    r = co._pinned(*S3M_READ)
    x = r["S"]["M"][str(s1.BAR_TAU)] if str(s1.BAR_TAU) in r["S"]["M"] else r["S"]["M"][s1.BAR_TAU]
    if len(x) != n or r.get("tau") != s1.BAR_TAU or r.get("k") != n:
        raise C8ps3pRefused(f"(s3m)'s S_M: {len(x)} items at τ {r.get('tau')}, k {r.get('k')}; want {n}")
    return x


def _logs_beside() -> dict:
    from trackC_writeup import c8ps1e as se
    out = {}
    others = [(k, cm.ROOTS[k]) for k in ("XM_3", "XM0_3")] + [(k, rv.ROOTS[k]) for k in (rv.E, rv.TWIN)]
    for x, root in [(r, ROOTS[r]) for r in RUNS] + others:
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
        raise C8ps3pRefused(f"--out {out} is not {s1.DATA / OUT}")
    chk = {r: check(r) for r in RUNS}
    items = n2._items()
    cal = rv.calibration(items)
    if not all(cal["checks"].values()):
        raise C8ps3pRefused(f"calibration failed: {cal['checks']}")
    c = {r: counts(r, items) for r in RUNS}
    sa, sl = rv.s_of(c["XMa_3"], c["XMa0_3"]), rv.s_of(c["XMl_3"], c["XMl0_3"])
    t = s1.BAR_TAU
    summ = summarise(sa[t], sl[t], cal["SE"][t], xm_items(len(items)))
    idx = rv.boot_idx(len(items))
    own_a, own_l = rv.s_of(c["XMa0_3"], cal["twin_early"]), rv.s_of(c["XMl0_3"], cal["twin_early"])
    beside = {
        "S_all_taus": {"a": {k: float(np.mean(v)) for k, v in sa.items()}, "l": {k: float(np.mean(v)) for k, v in sl.items()}},
        "swap_own_excess": {"XMa0_minus_BK3": float(np.mean(own_a[t])), "ci_a": rv.ci_of(own_a[t], idx),
                            "XMl0_minus_BK3": float(np.mean(own_l[t])), "ci_l": rv.ci_of(own_l[t], idx)},
        "per_state": {r: {"states": list(STATES), "mean_count": np.asarray(c[r][t]).mean(axis=0).tolist()} for r in RUNS},
        "frac_items_pos": {"a": float((np.asarray(sa[t]) > 0).mean()), "l": float((np.asarray(sl[t]) > 0).mean())},
        "m_share": chk["XMa_3"]["m_share"],
        "logs": _logs_beside(),
    }
    body = {"design": DESIGN, "code": code_sha(), "group_helper": group_helper_sha(), "tau": t, "split": "val", "k": len(items),
            "inputs": inputs(items),
            "checks": {r: {k: v for k, v in chk[r].items() if k not in ("sources", "m_share")} for r in RUNS},
            "sources": chk["XMa_3"]["sources"], "calibration": cal["checks"], "S_E_cal": cal["S_E"],
            "summary": summ, "S": {"a": sa, "l": sl}, "beside": beside}
    write_record(out / "read.json", body, require=(("summary", "ci_S_a"), ("summary", "ci_S_l")),
                 allow_constant={"checks": "identical starts give equal first losses", "calibration": "booleans",
                                 "sources": "two digests",
                                 "summary/ci_S_a": "every item's S_a equal gives a zero-width CI, a valid answer",
                                 "summary/ci_S_l": "every item's S_l equal gives a zero-width CI, a valid answer"})
    print(json.dumps({k: summ[k] for k in ("S_a", "S_l", "ci_S_a", "ci_S_l", "wording", "corner_wordings")}
                     | {"a_minus_l": summ["paired"]["a_minus_l"], "S_E": summ["S_E"], "S_M": summ["S_M"]}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="c8ps3p")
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
