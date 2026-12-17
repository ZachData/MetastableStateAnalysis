"""
trackC_writeup/c8ps3q.py — C8′ (s3q): does any change of m break the pairing? (`design-C8ps3q.md`, EXTENDED_STATE
X6d, read as description). The two runs (``c8ps3q_train.py``) are checked against their table and sources, recorded
by (n2)'s producer unchanged at S's four states, and read as S_r = S(XMr − BK_3) and S_o = S(XMo − BK_3) at 288–352
by `c8ps1`'s count. The calibration is (s3v)'s (`c8ps3v.calibration`, unchanged; it also yields BK_3's counts);
(s3p)'s per-item S_l is read from its pinned record. ``describe`` is the design's wording table, pure (tested in
`tests/test_trackC_c8ps3q.py`).

    export METS_DATA=/run/media/system/WDS_500/Mets/data; O="$METS_DATA/trackC/c8p/2026-12-16-s3q"
    python -m trackC_writeup.c8ps3q check --run XMr_3                        # CPU
    python -m trackC_writeup.c8ps3q arm-records --run XMr_3 --out "$O/arm"   # ≈ 4 GPU-min
    python -m trackC_writeup.c8ps3q read --out "$O"                          # CPU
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
from trackC_writeup import c8ps3p as rp
from trackC_writeup import c8ps3q_train as tq
from trackC_writeup import c8ps3v as rv

DESIGN = "trackC_writeup/design-C8ps3q.md"
RUNS = tuple(tq.RUNS)
ROOTS = {r: tq.ROOT / r for r in RUNS}
OUT = "trackC/c8p/2026-12-16-s3q"
STATES = s1.STATES                                # 288, 304, 320, 352
S3P_READ = ("trackC/c8p/2026-12-16-s3p/read.json", "54ca24b03c29")   # re-pinned 2026-12-17: (s3p) re-read with `inputs` recorded (CodeRabbit on #486), every other value identical; before: d4e15de32922
#   (s3p)'s per-item S_l (MLP swap); re-read
#   2026-12-16 09:37 with the swapped-name check (CodeRabbit on #485 round 3), S identical; first pinned d9fb2ca394ad
CARRY, NONE = cm.CARRY, cm.NONE                  # 2.50, 0.50: (s3v)'s placed bars
FRAGILE, CONTENT_OTHER_KEEPS, CONTENT_OTHER_NEEDED, GRADED = (
    "a random change of the swap's size in the MLPs removes it as the swap did: the pairing breaks under any change "
    "of m this large (fragile; (s3p) does not locate it)",
    "the content of the swapped m matters, not its size, and the other tensors' swap keeps it: the pairing sits in "
    "the attention and MLP m",
    "the content of the swapped m matters, not its size, and the other tensors' m is needed too: every group's m "
    "must be 256's",
    "graded")


class C8ps3qRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8ps3q.py", "trackC_writeup/c8ps3q_train.py"):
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
    return len(names) == len(set(names)) == tq.GROUP_COUNTS[group] and all(fb.group_of_name(n) == group for n in names)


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


#: moved to c8ps3p so (s3p)'s read records it too (CodeRabbit on #486); s3q imports s3p, not the reverse
inputs = rp.inputs


# ---------------------------------------------------------------- the wording (pure)

def describe(Sr: float, So: float) -> str:
    """The design's table, first match wins (description: no label is registered)."""
    if Sr <= NONE:
        return FRAGILE
    if Sr >= CARRY and So >= CARRY:
        return CONTENT_OTHER_KEEPS
    if Sr >= CARRY and So <= NONE:
        return CONTENT_OTHER_NEEDED
    return GRADED


def summarise(sr: Sequence[float], so: Sequence[float], sE: Sequence[float], sl: Sequence[float]) -> dict:
    """Point means, CIs (5000 draws over items, seed 0, the same draws for every quantity), the wording, its corners,
    the ratios to S_E with CIs, and the paired S_r − S_l beside."""
    sr, so, sE, sl = (np.asarray(x, float) for x in (sr, so, sE, sl))
    if not (sr.shape == so.shape == sE.shape == sl.shape) or sr.ndim != 1 or not len(sr):
        raise C8ps3qRefused(f"S per item: shapes {sr.shape}, {so.shape}, {sE.shape}, {sl.shape}")
    idx = rv.boot_idx(len(sr))
    Sr, So, SE, Sl = (float(x.mean()) for x in (sr, so, sE, sl))
    cr, co = rv.ci_of(sr, idx), rv.ci_of(so, idx)
    corners = sorted({describe(a, b) for a in cr for b in co})
    return {"S_r": Sr, "S_o": So, "S_E": SE, "S_l": Sl, "ci_S_r": cr, "ci_S_o": co,
            "S_r_over_S_E": Sr / SE, "S_o_over_S_E": So / SE,
            "ci_S_r_over_S_E": cm.ratio_ci(sr, sE, idx), "ci_S_o_over_S_E": cm.ratio_ci(so, sE, idx),
            "wording": describe(Sr, So), "corner_wordings": corners, "same_at_every_corner": len(corners) == 1,
            "paired": {"r_minus_l": {"mean": float((sr - sl).mean()), "ci": rv.ci_of(sr - sl, idx)}}}


# ---------------------------------------------------------------- checks

def _meta(run: str) -> dict:
    return json.loads((ROOTS[run] / "meta.json").read_text())


def check_a0_256(run: str) -> dict:
    """The run's saved step-256 weights equal A0's step-256 file bit for bit (independent of the trainer's check)."""
    from safetensors.numpy import load_file
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_train as pt
    src = pt._sd(ct.ckpt_dir(pt.C4_ROOT, "A0", tq.EARLY))
    got = load_file(str(ROOTS[run] / "ckpt" / f"step{tq.EARLY}" / "model.safetensors"))
    return cm.same_tensors(src, got, f"{run}'s step {tq.EARLY}")


def meta_ok(m: dict, run: str) -> bool:
    """A run's meta.json against its table (pure; tested)."""
    grp, mode = tq.RUNS[run]
    mx, src = m.get("mix") or {}, m.get("sources") or {}
    ok = (m.get("seed_order") == tq.SEED_ORDER and m.get("perm_sha256") == "f35f66d80f48"
          and m.get("foreign_group") == grp and m.get("mode") == mode and m.get("high") == list(tq.high(run))
          and m.get("from") == tq.EARLY and m.get("until") == tq.UNTIL
          and bool(mx.get("weights_bit_equal")) and bool(mx.get("moments_bit_equal"))
          and mx.get("opt_step") == [tq.EARLY] and mx.get("foreign_group") == grp and mx.get("mode") == mode
          and mx.get("n_swapped") == tq.GROUP_COUNTS[grp] and len(m.get("swapped_names") or []) == tq.GROUP_COUNTS[grp]
          and str(src.get("foreign_sha256", "")).startswith(tq.FOREIGN_SHA)
          and str(src.get("own_sha256", "")).startswith(tq.OWN_SHA))
    if ok and mode == "random":
        ds = mx.get("delta") or {}
        ok = (m.get("seed_delta") == tq.SEED_DELTA and mx.get("seed") == tq.SEED_DELTA
              and ds.get("n") == tq.GROUP_COUNTS[grp] and len(ds.get("size_ratio") or []) == 2
              and all(abs(r - 1) <= tq.SIZE_TOL for r in ds["size_ratio"]))
    return ok


def check(run: str) -> dict:
    """A run against its table and sources: done, not refused, its meta.json's fields, the trainer's code, lr exactly
    the table's at every logged update, and its 256 weights A0's."""
    from core import train_guard as tg
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8ps1e as se
    if run not in RUNS:
        raise C8ps3qRefused(f"run {run}")
    b = ROOTS[run]
    if tg.refusal(b) is not None:
        raise C8ps3qRefused(f"{run} was refused: {tg.refusal(b)}")
    if not (b / "done.json").exists():
        raise C8ps3qRefused(f"{run} has no done.json")
    for s in (tq.EARLY,) + STATES:
        tg.check_readable(b, s)
    m = _meta(run)
    if not meta_ok(m, run):
        raise C8ps3qRefused(f"{run}'s meta.json does not match its table: {json.dumps(m)[:500]}")
    if m.get("code") != tq.codes():
        raise C8ps3qRefused(f"{run} was trained by other code: {m.get('code')}")
    if not names_ok(m.get("swapped_names"), tq.RUNS[run][0]) or set(m["swapped_names"]) != model_names(tq.RUNS[run][0]):
        raise C8ps3qRefused(f"{run}: the swapped names are not the {tq.RUNS[run][0]} group's")
    lg = se._log(b)
    if sorted(lg) != list(range(tq.EARLY + 1, tq.UNTIL + 1)):
        raise C8ps3qRefused(f"{run}'s log covers {min(lg)}–{max(lg)} ({len(lg)} updates)")
    bad = [s for s in lg if not np.isclose(lg[s]["lr"], tq.rate(run, s) * cp.PEAK, rtol=1e-9, atol=0)]
    if bad:
        raise C8ps3qRefused(f"{run}: lr off its table at {bad[:5]}")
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
        raise C8ps3qRefused(f"{f}: made under other code or producers, from another checkpoint or item")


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
        raise C8ps3qRefused(f"arm-records needs --run {'|'.join(RUNS)}")
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT / "arm").resolve():
        raise C8ps3qRefused(f"--out {out} is not {s1.DATA / OUT / 'arm'}")
    pp._ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ps3qRefused("the library's val prefix is not the one U1c read")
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


def xl_items(n: int) -> list:
    """(s3p)'s per-item S_l (T288_3's m on the MLPs) at τ from its pinned read record."""
    from trackC_writeup import c8po as co
    r = co._pinned(*S3P_READ)
    x = r["S"]["l"][str(s1.BAR_TAU)] if str(s1.BAR_TAU) in r["S"]["l"] else r["S"]["l"][s1.BAR_TAU]
    if len(x) != n or r.get("tau") != s1.BAR_TAU or r.get("k") != n:
        raise C8ps3qRefused(f"(s3p)'s S_l: {len(x)} items at τ {r.get('tau')}, k {r.get('k')}; want {n}")
    return x


def _logs_beside() -> dict:
    from trackC_writeup import c8ps1e as se
    out = {}
    others = [(k, rp.ROOTS[k]) for k in ("XMl_3", "XMa_3")] + [(k, cm.ROOTS[k]) for k in ("XM_3",)] \
        + [(k, rv.ROOTS[k]) for k in (rv.E, rv.TWIN)]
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
        raise C8ps3qRefused(f"--out {out} is not {s1.DATA / OUT}")
    chk = {r: check(r) for r in RUNS}
    items = n2._items()
    cal = rv.calibration(items)
    if not all(cal["checks"].values()):
        raise C8ps3qRefused(f"calibration failed: {cal['checks']}")
    c = {r: counts(r, items) for r in RUNS}
    sr, so = rv.s_of(c["XMr_3"], cal["twin_early"]), rv.s_of(c["XMo_3"], cal["twin_early"])
    t = s1.BAR_TAU
    summ = summarise(sr[t], so[t], cal["SE"][t], xl_items(len(items)))
    beside = {
        "S_all_taus": {"r": {k: float(np.mean(v)) for k, v in sr.items()}, "o": {k: float(np.mean(v)) for k, v in so.items()}},
        "per_state": {r: {"states": list(STATES), "mean_count": np.asarray(c[r][t]).mean(axis=0).tolist()} for r in RUNS}
        | {"BK_3": {"states": list(STATES), "mean_count": np.asarray(cal["twin_early"][t]).mean(axis=0).tolist()}},
        "frac_items_pos": {"r": float((np.asarray(sr[t]) > 0).mean()), "o": float((np.asarray(so[t]) > 0).mean())},
        "delta": chk["XMr_3"]["mix"].get("delta"),
        "m_share": chk["XMr_3"]["m_share"],
        "logs": _logs_beside(),
    }
    body = {"design": DESIGN, "code": code_sha(), "group_helper": group_helper_sha(), "tau": t, "split": "val", "k": len(items),
            "inputs": inputs(items),
            "checks": {r: {k: v for k, v in chk[r].items() if k not in ("sources", "m_share")} for r in RUNS},
            "sources": chk["XMr_3"]["sources"], "calibration": cal["checks"], "S_E_cal": cal["S_E"],
            "summary": summ, "S": {"r": sr, "o": so}, "beside": beside}
    write_record(out / "read.json", body, require=(("summary", "ci_S_r"), ("summary", "ci_S_o")),
                 allow_constant={"checks": "both runs pass the same boolean checks", "calibration": "booleans",
                                 "sources": "two digests", "inputs": "names, hashes and versions",
                                 "summary/ci_S_r": "every item's S_r equal gives a zero-width CI, a valid answer",
                                 "summary/ci_S_o": "every item's S_o equal gives a zero-width CI, a valid answer"})
    print(json.dumps({k: summ[k] for k in ("S_r", "S_o", "ci_S_r", "ci_S_o", "wording", "corner_wordings")}
                     | {"r_minus_l": summ["paired"]["r_minus_l"], "S_E": summ["S_E"], "S_l": summ["S_l"]}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="c8ps3q")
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
