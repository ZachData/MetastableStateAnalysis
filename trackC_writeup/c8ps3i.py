"""
trackC_writeup/c8ps3i.py — C8′ (s3i), Blocked 251 (c): a fifth foreign-but-matched Adam state (`design-C8ps3i.md`).
(s3h)'s reader for state I: the rebuild I256 and the arms run under ``c8ps3i_train.py`` (``c8pforeign_train --state
I``); ``predict`` writes c_I and the √v correlation before either arm (description, no rank rule); ``read`` gives R_i
((s3g)'s rule and bars, `c8ps3h.r_h` unchanged) and the four-state statement.

Every function that reads `c8pforeign_train`'s state sets it to I first (`_use`), so importing this beside `c8ps3h`
(which sets H at import) leaves either correct at call time.

    export METS_DATA=/run/media/system/WDS_500/Mets/data; O="$METS_DATA/trackC/c8p/2026-12-20-s3i"
    python -m trackC_writeup.c8ps3i predict --out "$O"                      # CPU, after the gate, before the arms
    python -m trackC_writeup.c8ps3i arm-records --run XI_3 --out "$O/arm"   # ≈ 4 GPU-min (both arms trained first)
    python -m trackC_writeup.c8ps3i read --out "$O"                         # CPU
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pforeign_train as tf
from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps3g as g
from trackC_writeup import c8ps3h as h
from trackC_writeup import c8ps3i_train as ti
from trackC_writeup import c8ps3v as v
from trackC_writeup import c8ps3v_train as tv

DESIGN = "trackC_writeup/design-C8ps3i.md"
REBUILD, RUNS = "I256", ("XI_3", "XI0_3")
CONTROL = {RUNS[0]: RUNS[1]}
STATES = {r: v.EARLY4 for r in RUNS}                    # 288, 304, 320, 352
ROOT = tf.ROOT_OF("I")
ROOTS = {**h.ROOTS, **{r: ROOT / r for r in RUNS + (REBUILD,)}}
OUT = "trackC/c8p/2026-12-20-s3i"
S3H_READ = "trackC/c8p/2026-12-18-s3h/read.json"
S3H_PREDICT = "trackC/c8p/2026-12-18-s3h/predict.json"
PIN_SHA = {**h.PIN_SHA, S3H_READ: "17a4641d34954cc332213b292beb3c99df143ef63d11d86b02eed8d403808385",
           S3H_PREDICT: "e866fd23f13c"}                 # predict.json pinned by prefix (`status-C.md` "C8′ (s3h)")
#: the frozen labels already read (design (ii))
EARLIER_LABELS = {"F": "graded", "G": "keeps", "H": "keeps"}
MOST, SPLIT = "most keep", "split"


class C8ps3iRefused(RuntimeError):
    pass


def code_sha() -> str:
    hh = hashlib.sha256()
    for f in ("trackC_writeup/c8ps3i.py", "trackC_writeup/c8ps3i_train.py", "trackC_writeup/c8ps3h.py",
              "trackC_writeup/c8pforeign_train.py"):
        hh.update((REPO / f).read_bytes())
    return hh.hexdigest()[:12]


def _use() -> None:
    ti.extend()
    tf.use("I")


def _pinned(rel: str) -> dict:
    raw = (s1.DATA / rel).read_bytes()
    if not hashlib.sha256(raw).hexdigest().startswith(PIN_SHA[rel]):
        raise C8ps3iRefused(f"{rel} is not the pinned file {PIN_SHA[rel][:12]}")
    return json.loads(raw)


# ---------------------------------------------------------------- the rules (pure)

def four_state(r_i: str, earlier: Dict[str, str] = EARLIER_LABELS) -> dict:
    """Design (ii): over F, G, H, I, "most keep" if ≥ 3 read "keeps", else "split" (the design's two outcomes)."""
    labs = {**earlier, "I": r_i}
    n = sum(x == "keeps" for x in labs.values())
    if r_i == s1.CHECK_FAILED:
        return {"statement": s1.CHECK_FAILED, "labels": labs, "n_keeps": n}
    return {"statement": MOST if n >= 3 else SPLIT, "labels": labs, "n_keeps": n}


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    rx, ry = (np.argsort(np.argsort(np.asarray(a, float))) for a in (xs, ys))
    if len(set(map(float, xs))) < len(xs) or len(set(map(float, ys))) < len(ys):
        raise C8ps3iRefused("ties: Spearman's ρ by ranks needs distinct values")
    return float(np.corrcoef(rx, ry)[0, 1])


def relabel(rh: dict) -> dict:
    """`c8ps3h.r_h`'s output for state I (its keys say H)."""
    m = {"R_h": "R_i", "S_H": "S_I", "ci_S_H": "ci_S_I", "S_H_over_S_E": "S_I_over_S_E",
         "S_H_minus_S_G": "S_I_minus_S_G", "ci_S_H_minus_S_G": "ci_S_I_minus_S_G", "H_against_G": "I_against_G"}
    return {m.get(k, k): v_ for k, v_ in rh.items()}


# ---------------------------------------------------------------- checks

def _wrapper_ok(run: str) -> dict:
    p = ROOTS[run] / ti.WRAPPER
    got = json.loads(p.read_text()) if p.exists() else None
    want = {"c8ps3i_train": ti.code_sha(), "design": DESIGN}
    if got != want:
        raise C8ps3iRefused(f"{run} was not started by this c8ps3i_train: {got}")
    return got


def _gate() -> dict:
    gp = ROOTS[REBUILD] / "gate.json"
    if not gp.exists():
        raise C8ps3iRefused(f"{gp}: no gate yet")
    gt = json.loads(gp.read_text())
    if gt.get("passed") is not True or gt.get("code") != tf.codes() or gt.get("state") != {"letter": "I", "seed_f": 6}:
        raise C8ps3iRefused(f"{REBUILD}'s gate: passed {gt.get('passed')}, code {gt.get('code')}, state {gt.get('state')}")
    if tf.file_sha256(ROOTS[REBUILD] / "state256.pt") != gt.get("state256_sha256"):
        raise C8ps3iRefused(f"{REBUILD}/state256.pt is not the state the gate passed")
    return gt


def check_rebuild() -> dict:
    from core import train_guard as tg
    from trackC_writeup import c8ps1e as se
    _use()
    b = ROOTS[REBUILD]
    _wrapper_ok(REBUILD)
    if tg.refusal(b) is not None or not (b / "done.json").exists() or not (b / "state256.pt").exists():
        raise C8ps3iRefused(f"{REBUILD} refused, not done, or without state256.pt")
    m = json.loads((b / "meta.json").read_text())
    if m.get("seed_order") != 6 or m.get("state") != "I" or m.get("from") != 0 or m.get("until") != tf.EARLY \
            or m.get("code") != tf.codes() or m.get("n_micro") != 512 or m.get("compile") is not True:
        raise C8ps3iRefused(f"{REBUILD}'s meta.json does not match the table: {json.dumps(m)[:300]}")
    lg = se._log(b)
    if sorted(lg) != list(range(1, tf.EARLY + 1)) \
            or any(not np.isclose(lg[s]["lr"], tf.lr_of(REBUILD, s), rtol=1e-9, atol=0) for s in lg):
        raise C8ps3iRefused(f"{REBUILD}: log or lr off its table")
    gt = _gate()
    return {"updates": len(lg), "gate": {k: gt[k] for k in ("checks", "sum_sqrt_v_ratio", "group_median_sqrt_v_ratio",
                                                              "loss_abs_diff", "state256_sha256") if k in gt}}


def check(run: str) -> dict:
    """(s3h)'s ``check`` for an arm of state I, plus its wrapper digest."""
    from core import train_guard as tg
    from trackC_writeup import c8pop_twin as tw
    from trackC_writeup import c8ps1e as se
    _use()
    if run not in RUNS:
        raise C8ps3iRefused(f"run {run}")
    _wrapper_ok(run)
    b = ROOTS[run]
    if tg.refusal(b) is not None or not (b / "done.json").exists():
        raise C8ps3iRefused(f"{run} was refused or is not done")
    s0 = tf.START[run]
    for s in (s0,) + STATES[run]:
        tg.check_readable(b, s)
    m = json.loads((b / "meta.json").read_text())
    sw = m.get("swap") or {}
    if m.get("seed_order") != tv.SEED_ORDER or m.get("perm_sha256") != "f35f66d80f48" or m.get("state") != "I" \
            or m.get("weights") != "A0_256" or m.get("opt_state") != f"{REBUILD}_256" \
            or m.get("high") != list(tf.HIGH[run]) or m.get("from") != s0 or m.get("until") != tf.UNTIL[run] \
            or not (sw.get("weights_bit_equal") and sw.get("mv_bit_equal")) or sw.get("opt_step") != [tf.EARLY]:
        raise C8ps3iRefused(f"{run}'s meta.json does not match its table: {json.dumps(m)[:400]}")
    if m.get("code") != tf.codes() or m.get("replay_code") != tf.codes():
        raise C8ps3iRefused(f"{run} was trained by other code: {m.get('code')}")
    if m.get("state256_sha256") != _gate()["state256_sha256"]:
        raise C8ps3iRefused(f"{run} loaded state {str(m.get('state256_sha256'))[:12]}, not the gate's")
    lg = se._log(b)
    if sorted(lg) != list(range(s0 + 1, tf.UNTIL[run] + 1)):
        raise C8ps3iRefused(f"{run}'s log covers {min(lg)}–{max(lg)} ({len(lg)} updates)")
    bad = [s for s in lg if not np.isclose(lg[s]["lr"], tf.lr_of(run, s), rtol=1e-9, atol=0)]
    if bad:
        raise C8ps3iRefused(f"{run}: lr off its table at {bad[:5]}")
    res = {"run": run, "updates": len(lg), "swap": sw}
    ctl = CONTROL.get(run)
    if ctl is not None:
        lc = se._log(ROOTS[ctl])
        d0 = abs(lg[s0 + 1]["loss"] - lc[s0 + 1]["loss"])
        same0 = v._same_bytes(b / "ckpt" / f"step{s0}", ROOTS[ctl] / "ckpt" / f"step{s0}")
        last = STATES[run][-1]
        differ = not v._same_bytes(b / "ckpt" / f"step{last}", ROOTS[ctl] / "ckpt" / f"step{last}")
        if d0 > tw.LOSS0_TOL or not same0 or not differ:
            raise C8ps3iRefused(f"{run} against {ctl}: first loss differs by {d0:.2e}, start shared {same0}, "
                                f"end differs {differ}")
        res.update(control=ctl, first_loss_diff=d0, start_shared=same0, end_differs=differ)
    print(json.dumps({"check": "pass", **res}))
    return res


# ---------------------------------------------------------------- before the arms

def _arms_untouched() -> bool:
    return not any((ROOTS[r] / x).exists() for r in RUNS for x in ("meta.json", "train_log.jsonl", "resume.pt"))


def predict(a) -> int:
    """c_I and the √v correlation (per group and mean), written once to predict.json before either arm (no rule)."""
    import torch
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_bk as bk
    from trackC_writeup import c8ps3f_beside as fb
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT).resolve():
        raise C8ps3iRefused(f"--out {out} is not {s1.DATA / OUT}")
    if (out / "predict.json").exists():
        raise C8ps3iRefused(f"{out / 'predict.json'} exists: write-once")
    if not _arms_untouched():
        raise C8ps3iRefused("an arm has started: the design writes c_I before either arm trains")
    rb = check_rebuild()
    model = ct.build("cpu")
    names = fb.optimizer_names(model, ct.make_opt(model))
    group_of = lambda i: fb.group_of_name(names[i])      # noqa: E731
    sa = bk._moments("cpu")["state"]
    st = torch.load(ROOTS[REBUILD] / "state256.pt", map_location="cpu", weights_only=False)
    if int(st["step"]) != tf.EARLY:
        raise C8ps3iRefused(f"state256.pt at {st['step']}")
    comp = fb.compare(sa, st["opt"]["state"], group_of)
    c_i = h.c_of(comp)
    sqv = float(np.mean([x["sqrt_v_corr"] for x in comp.values() if isinstance(x, dict) and "sqrt_v_corr" in x]))
    body = {"design": DESIGN, "code": code_sha(), "rebuild": rb, "closeness_I": comp, "c_I": c_i,
            "sqrt_v_corr_I": sqv, "rule": "none (description; design (ii))", "arms_untouched": True}
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "predict.json.tmp"
    tmp.write_text(json.dumps(body, indent=1) + "\n")  # json-writer: the write-once closeness record, read back by read
    if (out / "predict.json").exists() or not _arms_untouched():
        raise C8ps3iRefused("predict.json appeared, or an arm started, while predict ran")
    tmp.replace(out / "predict.json")
    print(json.dumps({"c_I": c_i, "sqrt_v_corr_I": sqv}))
    return 0


def _predicted() -> dict:
    p = s1.DATA / OUT / "predict.json"
    if not p.exists():
        raise C8ps3iRefused("no predict.json")
    body = json.loads(p.read_text())
    if p.stat().st_mtime > min((ROOTS[r] / "meta.json").stat().st_mtime for r in RUNS):
        raise C8ps3iRefused("predict.json is newer than an arm's meta.json: not written before the arms")
    return {**body, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


# ---------------------------------------------------------------- records and the read

def _check_rec(r: dict, run: str, s: int, item_sha: str, f: Path) -> None:
    from trackC_writeup import c8pn2 as n2
    if r.get("code") != n2.code_sha() or r.get("deps") != n2.deps() or r.get("arm") != run \
            or r.get("step") != s or r.get("item_sha") != item_sha \
            or Path(r.get("source", "")).resolve() != (ROOTS[run] / "ckpt" / f"step{s}").resolve():
        raise C8ps3iRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def arm_records(a) -> int:
    from core import library
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn2 as n2
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    from trackC_writeup import c8pp as pp
    run = a.run
    if run not in RUNS:
        raise C8ps3iRefused(f"arm-records needs --run {'|'.join(RUNS)}")
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT / "arm").resolve():
        raise C8ps3iRefused(f"--out {out} is not {s1.DATA / OUT / 'arm'}")
    pp._ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ps3iRefused("the library's val prefix is not the one U1c read")
    check(run)
    items = n2._items()
    torch, device, tok, cr = cm._setup()
    first = True
    for s in STATES[run]:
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


def counts(arm: str, items, states: Sequence[int], taus=s1.TAUS) -> dict:
    from trackC_writeup import c8pn2 as n2
    base = s1.DATA / OUT / "arm"
    c = {k: np.zeros((len(items), len(states)), int) for k in taus}
    for j, it in enumerate(items):
        for i, s in enumerate(states):
            f = n2.rec_path(base, arm, s, it.key)
            r = json.loads(f.read_text())
            _check_rec(r, arm, s, it.sha256, f)
            for k in taus:
                c[k][j, i] = s1.count_of(r["e1c"], k)
    return c


def _per_item(rel: str, key: tuple, mean_key: tuple, n: int) -> list:
    r = _pinned(rel)
    if r.get("split") != "val" or r.get("k") != n:
        raise C8ps3iRefused(f"{rel}: split {r.get('split')}, k {r.get('k')}")
    x, m = r, r
    for k in key:
        x = x[k]
    for k in mean_key:
        m = m[k]
    if len(x) != n or abs(float(np.mean(x)) - m) > 1e-9:
        raise C8ps3iRefused(f"{rel}: per-item S has {len(x)} items, mean {np.mean(x)} vs {m}")
    return x


def read(a) -> int:
    from core.records import write_record
    from trackC_writeup import c8pn2 as n2
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT).resolve():
        raise C8ps3iRefused(f"--out {out} is not {s1.DATA / OUT}")
    rb = check_rebuild()
    chk = {r: check(r) for r in RUNS}
    pr = _predicted()
    items = n2._items()
    cal = v.calibration(items)
    if not all(cal["checks"].values()):
        raise C8ps3iRefused(f"calibration failed: {cal['checks']}")
    t = s1.BAR_TAU
    sG = _per_item(h.S3G_READ, ("S", "G", t), ("R_g", "S_G"), len(items))
    sH = _per_item(S3H_READ, ("S", "H", t), ("R_h", "S_H"), len(items))
    c = {r: counts(r, items, STATES[r]) for r in RUNS}
    sI = v.s_of(c[RUNS[0]], c[RUNS[1]])
    ri = relabel(h.r_h(True, sI[t], cal["S_E"], sG))
    idx = v.boot_idx(len(items))
    dH = np.asarray(sI[t], float) - np.asarray(sH, float)
    four = four_state(ri["R_i"])
    own = v.s_of(c[RUNS[1]], cal["twin_early"])
    hp = _pinned(S3H_PREDICT)
    pts = {k: (x["c"], x["S"]) for k, x in hp["earlier"].items()}
    pts.update({"H": (hp["c_H"], float(np.mean(sH))), "I": (pr["c_I"], ri["S_I"])})
    bs = _pinned(h.S3G_BESIDE)["rank"]["sqrt_v_corr"]["score"]
    sqv = {k: float(bs[h.BESIDE_KEY[k]]) for k in ("A", "F", "G")}
    sqv.update({"H": hp["sqrt_v_corr_H"], "I": pr["sqrt_v_corr_I"]})
    reb = ("F", "G", "H", "I")
    Ss = [pts[k][1] for k in reb]
    others = [pts[k][1] for k in ("G", "H", "I")]
    beside = {
        "S_I_minus_S_H": {"mean": float(dH.mean()), "ci": v.ci_of(dH, idx)},
        "S_all_taus": {k: float(np.mean(x)) for k, x in sI.items()},
        "XI0_minus_BK3": {"mean": float(np.mean(own[t])), "ci": v.ci_of(own[t], idx)},
        "per_state": {r: {"states": list(STATES[r]), "mean_count": np.asarray(c[r][t]).mean(axis=0).tolist()} for r in RUNS},
        "frac_items_pos": float((np.asarray(sI[t]) > 0).mean()),
        "five_states": {"S_over_S_E": {k: s / cal["S_E"] for k, (_, s) in pts.items()},
                        "dir_cos": {k: c_ for k, (c_, _) in pts.items()}, "sqrt_v_corr": sqv},
        "spearman_rebuilt": {"dir_cos": spearman([pts[k][0] for k in reb], Ss),
                             "sqrt_v_corr": spearman([sqv[k] for k in reb], Ss)},
        "F_position": {"S_F": pts["F"][1], "min_of_others": min(others), "gap": min(others) - pts["F"][1],
                       "spread_of_others": max(others) - min(others)},
    }
    body = {"design": DESIGN, "code": code_sha(), "tau": t, "split": "val", "k": len(items), "rebuild": rb,
            "checks": chk, "calibration": cal["checks"], "R_i": ri, "four_state": four,
            "predict_sha256": pr["sha256"], "S": {"I": sI}, "beside": beside}
    write_record(out / "read.json", body, require=(("R_i", "ci_S_I"),),
                 allow_constant={"checks": "identical starts give equal first losses", "calibration": "booleans",
                                 "rebuild": "a run's own description", "four_state": "labels",
                                 "R_i/ci_S_I": "every item's S_I equal gives a zero-width CI, a valid answer"})
    print(json.dumps({"R_i": ri["R_i"], "S_I": ri["S_I"], "ci": ri["ci_S_I"], "robust": ri["robust"],
                      "S_E": cal["S_E"], "four_state": four["statement"], "c_I": pr["c_I"]}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="c8ps3i")
    ap.add_argument("cmd", choices=("check", "check-rebuild", "predict", "arm-records", "read"))
    ap.add_argument("--run", choices=RUNS)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        check(a.run)
        return 0
    if a.cmd == "check-rebuild":
        print(json.dumps(check_rebuild()))
        return 0
    return {"predict": predict, "arm-records": arm_records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
