"""
trackC_writeup/c8ps3r.py — C8′ (s3r): is the swap's effect the window's loss spike, or 256's m? (`design-C8ps3r.md`,
EXTENDED_STATE X6e, read as description). The two runs (``c8ps3r_train.py``) are checked against their table and
sources, recorded by (n2)'s producer unchanged at S's four states, and read as S_f = S(XMf − BK_3) and
S_F = S(XMF − BK_3) at 288–352 by `c8ps1`'s count. The calibration is (s3v)'s (`c8ps3v.calibration`, unchanged; it also
yields BK_3's counts); (s3p)'s per-item S_l is read from its pinned record. Beside the wording, each arm is scored
against the spike pattern fixed in the design from `c8p_spike`'s post hoc table (an out-of-sample check of it).
``describe_*``, ``spike_check`` and ``summarise`` are pure (tested in `tests/test_trackC_c8ps3r.py`).

    export METS_DATA=/run/media/system/WDS_500/Mets/data; O="$METS_DATA/trackC/c8p/2026-12-16-s3r"
    python -m trackC_writeup.c8ps3r check --run XMf_3                        # CPU
    python -m trackC_writeup.c8ps3r arm-records --run XMf_3 --out "$O/arm"   # ≈ 4 GPU-min
    python -m trackC_writeup.c8ps3r read --out "$O"                          # CPU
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
from trackC_writeup import c8ps3q as rq
from trackC_writeup import c8ps3r_train as tr
from trackC_writeup import c8ps3v as rv

DESIGN = "trackC_writeup/design-C8ps3r.md"
RUNS = tuple(tr.RUNS)
ROOTS = {r: tr.ROOT / r for r in RUNS}
OUT = "trackC/c8p/2026-12-16-s3r"
STATES = s1.STATES                                # 288, 304, 320, 352
S3P_READ = rq.S3P_READ                            # (s3p)'s per-item S_l, pinned 54ca24b03c29 (12-17; first d4e15de32922)
CARRY, NONE = cm.CARRY, cm.NONE                  # 2.50, 0.50: (s3v)'s placed bars
#: the spike pattern, fixed from `c8p_spike`'s post hoc table (E's window rise 0.852 over BK_3) before any (s3r) update
E_RISE = 0.852
NEAR, LOW = E_RISE - 0.05, E_RISE - 0.2          # rise ≥ NEAR predicts share ≥ KEEP; rise ≤ LOW predicts share ≤ GONE
KEEP, GONE = 0.86, 0.11
FLIP_KEEPS, FLIP_REMOVES, F_REMOVES, F_KEEPS, GRADED = (
    "the swap's effect has a sign: the opposite change of the same size keeps the excess",
    "the flip removes it too: a change of this size along the swap's line breaks it, whichever sign",
    "a same-age foreign m on the MLPs removes it too: a real m of another order breaks it, not only a later one",
    "a same-age foreign m on the MLPs keeps it: what removes it is specific to the later (288) m",
    "graded")


class C8ps3rRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8ps3r.py", "trackC_writeup/c8ps3r_train.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- the wording (pure)

def describe_flip(Sf: float) -> str:
    if Sf >= CARRY:
        return FLIP_KEEPS
    if Sf <= NONE:
        return FLIP_REMOVES
    return GRADED


def describe_F(SF: float) -> str:
    if SF <= NONE:
        return F_REMOVES
    if SF >= CARRY:
        return F_KEEPS
    return GRADED


def spike_check(rise: float, share: float) -> str:
    """The design's out-of-sample check of the post hoc spike pattern, for one arm."""
    if rise >= NEAR:
        return "holds" if share >= KEEP else "fails"
    if rise <= LOW:
        return "holds" if share <= GONE else "fails"
    return "no prediction"


def summarise(sf: Sequence[float], sF: Sequence[float], sE: Sequence[float], sl: Sequence[float]) -> dict:
    """Point means, CIs (5000 draws over items, seed 0, the same draws for every quantity), each arm's wording and its
    corners, the ratios to S_E with CIs, and the paired S_f − S_l, S_F − S_l beside."""
    sf, sF, sE, sl = (np.asarray(x, float) for x in (sf, sF, sE, sl))
    if not (sf.shape == sF.shape == sE.shape == sl.shape) or sf.ndim != 1 or not len(sf):
        raise C8ps3rRefused(f"S per item: shapes {sf.shape}, {sF.shape}, {sE.shape}, {sl.shape}")
    idx = rv.boot_idx(len(sf))
    Sf, SF, SE, Sl = (float(x.mean()) for x in (sf, sF, sE, sl))
    cf, cF = rv.ci_of(sf, idx), rv.ci_of(sF, idx)
    corners_f, corners_F = sorted({describe_flip(a) for a in cf}), sorted({describe_F(a) for a in cF})
    return {"S_f": Sf, "S_F": SF, "S_E": SE, "S_l": Sl, "ci_S_f": cf, "ci_S_F": cF,
            "S_f_over_S_E": Sf / SE, "S_F_over_S_E": SF / SE,
            "ci_S_f_over_S_E": cm.ratio_ci(sf, sE, idx), "ci_S_F_over_S_E": cm.ratio_ci(sF, sE, idx),
            "wording_flip": describe_flip(Sf), "wording_F": describe_F(SF),
            "corners_flip": corners_f, "corners_F": corners_F,
            "same_at_every_corner": len(corners_f) == 1 and len(corners_F) == 1,
            "paired": {"f_minus_l": {"mean": float((sf - sl).mean()), "ci": rv.ci_of(sf - sl, idx)},
                       "F_minus_l": {"mean": float((sF - sl).mean()), "ci": rv.ci_of(sF - sl, idx)}}}


# ---------------------------------------------------------------- checks

def _meta(run: str) -> dict:
    return json.loads((ROOTS[run] / "meta.json").read_text())


def meta_ok(m: dict, run: str) -> bool:
    """A run's meta.json against its table (pure; tested)."""
    grp, mode = tr.RUNS[run]
    _, fsha = tr.source_of(run)
    mx, src = m.get("mix") or {}, m.get("sources") or {}
    ok = (m.get("seed_order") == tr.SEED_ORDER and m.get("perm_sha256") == "f35f66d80f48"
          and m.get("foreign_group") == grp and m.get("mode") == mode and m.get("high") == list(tr.high(run))
          and m.get("from") == tr.EARLY and m.get("until") == tr.UNTIL
          and bool(mx.get("weights_bit_equal")) and bool(mx.get("moments_bit_equal"))
          and mx.get("opt_step") == [tr.EARLY] and mx.get("foreign_group") == grp and mx.get("mode") == mode
          and mx.get("n_swapped") == tr.GROUP_COUNTS[grp] and len(m.get("swapped_names") or []) == tr.GROUP_COUNTS[grp]
          and str(src.get("foreign_sha256", "")).startswith(fsha)
          and str(src.get("own_sha256", "")).startswith(tr.OWN_SHA))
    if ok and mode == "flip":
        ds = mx.get("delta") or {}
        ok = (ds.get("n") == tr.GROUP_COUNTS[grp] and len(ds.get("size_ratio") or []) == 2
              and all(abs(r - 1) <= tr.SIZE_TOL for r in ds["size_ratio"])
              and len(ds.get("cos_with_swap") or []) == 2 and all(abs(c + 1) <= tr.COS_TOL for c in ds["cos_with_swap"]))
    return ok


def check_a0_256(run: str) -> dict:
    from safetensors.numpy import load_file
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_train as pt
    src = pt._sd(ct.ckpt_dir(pt.C4_ROOT, "A0", tr.EARLY))
    got = load_file(str(ROOTS[run] / "ckpt" / f"step{tr.EARLY}" / "model.safetensors"))
    return cm.same_tensors(src, got, f"{run}'s step {tr.EARLY}")


def check(run: str) -> dict:
    """A run against its table and sources: done, not refused, its meta.json's fields, the trainer's code, the swapped
    names, lr exactly the table's at every logged update, and its 256 weights A0's."""
    from core import train_guard as tg
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8ps1e as se
    if run not in RUNS:
        raise C8ps3rRefused(f"run {run}")
    b = ROOTS[run]
    if tg.refusal(b) is not None:
        raise C8ps3rRefused(f"{run} was refused: {tg.refusal(b)}")
    if not (b / "done.json").exists():
        raise C8ps3rRefused(f"{run} has no done.json")
    for s in (tr.EARLY,) + STATES:
        tg.check_readable(b, s)
    m = _meta(run)
    if not meta_ok(m, run):
        raise C8ps3rRefused(f"{run}'s meta.json does not match its table: {json.dumps(m)[:500]}")
    if m.get("code") != tr.codes():
        raise C8ps3rRefused(f"{run} was trained by other code: {m.get('code')}")
    if not rq.names_ok(m.get("swapped_names"), tr.RUNS[run][0]) or set(m["swapped_names"]) != rq.model_names(tr.RUNS[run][0]):
        raise C8ps3rRefused(f"{run}: the swapped names are not the {tr.RUNS[run][0]} group's")
    lg = se._log(b)
    if sorted(lg) != list(range(tr.EARLY + 1, tr.UNTIL + 1)):
        raise C8ps3rRefused(f"{run}'s log covers {min(lg)}–{max(lg)} ({len(lg)} updates)")
    bad = [s for s in lg if not np.isclose(lg[s]["lr"], tr.rate(run, s) * cp.PEAK, rtol=1e-9, atol=0)]
    if bad:
        raise C8ps3rRefused(f"{run}: lr off its table at {bad[:5]}")
    res = {"run": run, "updates": len(lg), "mix": m.get("mix"), "sources": m.get("sources"),
           "start": check_a0_256(run), "m_share": m.get("m_share")}
    print(json.dumps({"check": "pass", **{k: v for k, v in res.items() if k not in ("sources", "m_share")}}))
    return res


# ---------------------------------------------------------------- records

def _check_rec(r: dict, run: str, s: int, item_sha: str, f: Path) -> None:
    from trackC_writeup import c8pn2 as n2
    if r.get("code") != n2.code_sha() or r.get("deps") != n2.deps() or r.get("arm") != run \
            or r.get("step") != s or r.get("item_sha") != item_sha \
            or Path(r.get("source", "")).resolve() != (ROOTS[run] / "ckpt" / f"step{s}").resolve():
        raise C8ps3rRefused(f"{f}: made under other code or producers, from another checkpoint or item")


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
        raise C8ps3rRefused(f"arm-records needs --run {'|'.join(RUNS)}")
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT / "arm").resolve():
        raise C8ps3rRefused(f"--out {out} is not {s1.DATA / OUT / 'arm'}")
    pp._ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ps3rRefused("the library's val prefix is not the one U1c read")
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


def _windows() -> dict:
    """Mean window loss (257–272) and ‖g‖ after (273–288) for both runs, E and BK_3 (`c8p_spike.window_means`)."""
    from trackC_writeup import c8p_spike as sp
    from trackC_writeup import c8pn2 as n2
    roots = {**ROOTS, "E": rv.ROOTS[rv.E], "BK_3": rv.ROOTS[rv.TWIN]}
    return {k: sp.window_means(n2._log(r)) for k, r in roots.items()}


def f256_size() -> dict:
    """On the MLP tensors: ‖F256's m − B_K's m‖ against ‖T288_3's m − B_K's m‖ (beside; CPU)."""
    import torch
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_bk as bk
    from trackC_writeup import c8ps3f_beside as fb
    from trackC_writeup import c8ps3p_train as tp
    from trackC_writeup import c8ps3m_train as tm
    # the three sources are the design's pinned files now, not only when the runs were trained (CodeRabbit on #486)
    tm.check_source(bk.REBUILD / "A0" / "resume.pt", tr.OWN_SHA)
    for arm in ("XMf_3", "XMF_3"):
        tm.check_source(*tr.source_of(arm))
    model = ct.build(torch.device("cpu"))
    opt = ct.make_opt(model)
    groups = tp.groups_of(fb.optimizer_names(model, opt), fb.group_of_name)
    own = bk._moments(torch.device("cpu"))
    T = tr._load_foreign("XMf_3", "cpu")["opt"]
    F = tr._load_foreign("XMF_3", "cpu")["opt"]
    nT = nF = 0.0
    ratios, cos = [], []
    for i in sorted(groups):
        if groups[i] != "mlp":
            continue
        o = own["state"][i][tr.M].double()
        dT, dF = T["state"][i][tr.M].double() - o, F["state"][i][tr.M].double() - o
        nT += float(dT.pow(2).sum())
        nF += float(dF.pow(2).sum())
        ratios.append(float(dF.norm() / dT.norm()))
        cos.append(float(dF.flatten() @ dT.flatten() / (dF.norm() * dT.norm())))
    return {"F_over_T_total": (nF / nT) ** 0.5, "F_over_T_per_tensor": [min(ratios), max(ratios)],
            "cos_F_change_with_T_change": [min(cos), max(cos)]}


def read(a) -> int:
    from core.records import write_record
    from trackC_writeup import c8pn2 as n2
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT).resolve():
        raise C8ps3rRefused(f"--out {out} is not {s1.DATA / OUT}")
    chk = {r: check(r) for r in RUNS}
    items = n2._items()
    cal = rv.calibration(items)
    if not all(cal["checks"].values()):
        raise C8ps3rRefused(f"calibration failed: {cal['checks']}")
    c = {r: counts(r, items) for r in RUNS}
    sf, sF = rv.s_of(c["XMf_3"], cal["twin_early"]), rv.s_of(c["XMF_3"], cal["twin_early"])
    t = s1.BAR_TAU
    summ = summarise(sf[t], sF[t], cal["SE"][t], rq.xl_items(len(items)))
    w = _windows()
    rise = {k: w[k]["window"]["loss"] - w["BK_3"]["window"]["loss"] for k in (*RUNS, "E")}
    share = {"XMf_3": summ["S_f_over_S_E"], "XMF_3": summ["S_F_over_S_E"]}
    spike = {r: {"rise": rise[r], "share": share[r], "check": spike_check(rise[r], share[r])} for r in RUNS}
    beside = {
        "S_all_taus": {"f": {k: float(np.mean(v)) for k, v in sf.items()}, "F": {k: float(np.mean(v)) for k, v in sF.items()}},
        "per_state": {r: {"states": list(STATES), "mean_count": np.asarray(c[r][t]).mean(axis=0).tolist()} for r in RUNS}
        | {"BK_3": {"states": list(STATES), "mean_count": np.asarray(cal["twin_early"][t]).mean(axis=0).tolist()}},
        "frac_items_pos": {"f": float((np.asarray(sf[t]) > 0).mean()), "F": float((np.asarray(sF[t]) > 0).mean())},
        "flip_delta": chk["XMf_3"]["mix"].get("delta"),
        "f256_size": f256_size(),
        "m_share": {r: chk[r]["m_share"] for r in RUNS},
        "windows": w, "E_rise_now": rise["E"],
    }
    body = {"design": DESIGN, "code": code_sha(), "group_helper": rq.group_helper_sha(), "tau": t, "split": "val",
            "k": len(items), "inputs": rq.inputs(items),
            "checks": {r: {k: v for k, v in chk[r].items() if k not in ("sources", "m_share")} for r in RUNS},
            "sources": {r: chk[r]["sources"] for r in RUNS}, "calibration": cal["checks"], "S_E_cal": cal["S_E"],
            "summary": summ, "spike": spike, "S": {"f": sf, "F": sF}, "beside": beside}
    write_record(out / "read.json", body, require=(("summary", "ci_S_f"), ("summary", "ci_S_F")),
                 allow_constant={"checks": "both runs pass the same boolean checks", "calibration": "booleans",
                                 "sources": "digests", "inputs": "names, hashes and versions",
                                 "summary/ci_S_f": "every item's S_f equal gives a zero-width CI, a valid answer",
                                 "summary/ci_S_F": "every item's S_F equal gives a zero-width CI, a valid answer"})
    print(json.dumps({k: summ[k] for k in ("S_f", "S_F", "ci_S_f", "ci_S_F", "wording_flip", "wording_F",
                                           "corners_flip", "corners_F")} | {"spike": spike}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="c8ps3r")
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
