"""
trackC_writeup/c8ps3h.py — C8′ (s3h), X1c: a third foreign-but-matched Adam state (`design-C8ps3h.md`, frozen by the
user 2026-12-18, Blocked 250).  The rebuild H256 and the two arms run under ``c8pforeign_train.py --state H``; this is
s3g's reader (`c8ps3g.py`) for state H, plus the design's new statistic:

* ``predict`` (CPU; after the gate, **before either arm trains**; write-once): c_H, the carried-direction cosine of
  H256's state against A0's own at 256 (`c8ps3f_beside.compare`, groups through the optimiser's order, the mean over
  the MLP / attention / other medians, as (s3g)'s ``rank_table``), its rank among c_A, c_F, c_G (s3g's pinned
  ``beside_state.json``), and the predicted interval for S_H between the neighbouring states' S (pinned reads);
* ``read``: R_h (s3g's rule and bars on S(XH − XH0)) and the rank rule on S_H's CI against ``predict.json``.

The rules (``r_h``, ``predicted_interval``, ``rank_rule``) are pure and tested (`tests/test_trackC_c8ps3h.py`).

    export METS_DATA=/run/media/system/WDS_500/Mets/data; O="$METS_DATA/trackC/c8p/2026-12-18-s3h"
    python -m trackC_writeup.c8ps3h predict --out "$O"                      # CPU, after the gate, before the arms
    python -m trackC_writeup.c8ps3h arm-records --run XH_3 --out "$O/arm"   # ≈ 4 GPU-min (both arms trained first)
    python -m trackC_writeup.c8ps3h arm-records --run XH0_3 --out "$O/arm"
    python -m trackC_writeup.c8ps3h read --out "$O"                         # CPU: R_h and the rank rule
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pforeign_train as tf
from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps3g as g
from trackC_writeup import c8ps3v as v
from trackC_writeup import c8ps3v_train as tv

tf.use("H")
DESIGN = "trackC_writeup/design-C8ps3h.md"
REBUILD = tf.REBUILD
RUNS = tf.arms()                                        # ("XH_3", "XH0_3")
CONTROL = {RUNS[0]: RUNS[1]}
E, TWIN = v.E, v.TWIN
STATES = {r: v.EARLY4 for r in RUNS}                    # 288, 304, 320, 352
ROOTS = {**g.ROOTS, **{r: tf.ROOT / r for r in RUNS + (REBUILD,)}}   # s3g's (E, BK_3, XA, XF, XG) and H's
OUT = "trackC/c8p/2026-12-18-s3h"
RECS = {**{r: OUT + "/arm" for r in RUNS}, E: v.RECS[E], TWIN: v.RECS[TWIN]}
S3G_READ = "trackC/c8p/2026-12-14-s3g/read.json"
S3G_BESIDE = "trackC/c8p/2026-12-14-s3g/beside_state.json"
PIN_SHA = {**g.PIN_SHA,
           S3G_READ: "5abe228112d9a62efe1f733935f1ef98db8a112df56f0cdc83f2252a656bee3b",
           S3G_BESIDE: "37ba1dd1262b4fefa280bd59f78d7aef6911a5f2a9e670e25f43f60097442708"}
#: the three earlier states' keys in s3g's beside_state.json, by letter
BESIDE_KEY = {"A": "XA (T288_3 at 288)", "F": "XF (F256 at 256)", "G": "XG (G256 at 256)"}
TIE = 0.02                                              # design: c_H within 0.02 of a neighbour is a tie
HOLDS, BROKEN, UNCLEAR = "rank holds", "rank broken", "unclear"


class C8ps3hRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8ps3h.py", "trackC_writeup/c8pforeign_train.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def _pinned(rel: str) -> dict:
    raw = (s1.DATA / rel).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN_SHA[rel]:
        raise C8ps3hRefused(f"{rel} is not the pinned file {PIN_SHA[rel][:12]}")
    return json.loads(raw)


# ---------------------------------------------------------------- the rules (pure)

def c_of(compare_out: dict) -> float:
    """The design's c: the mean over the groups' medians of the carried-direction cosine (s3g's ``rank_table``)."""
    xs = [x["dir_cos"] for x in compare_out.values() if isinstance(x, dict) and "dir_cos" in x]
    if len(xs) != 3:
        raise C8ps3hRefused(f"c from {len(xs)} groups, not 3 (mlp, attn, other)")
    return float(np.mean(xs))


def predicted_interval(c_h: float, points: dict, tie: float = TIE) -> dict:
    """``points``: letter -> (c, S).  States sorted by c give len+1 slots; c_H's slot is the interval between its
    neighbours' S (open at the ends: −inf / +inf).  A neighbour within ``tie`` of c_H adds both slots beside it
    (the union of the two neighbouring intervals).  The slots must be contiguous; the result is [lo, hi]."""
    if not math.isfinite(c_h):
        raise C8ps3hRefused(f"c_H {c_h}")
    order = sorted(points, key=lambda k: points[k][0])
    cs = [points[k][0] for k in order]
    ss = [points[k][1] for k in order]
    if any(cs[i] == cs[i + 1] for i in range(len(cs) - 1)):
        raise C8ps3hRefused(f"two earlier states share c: {dict(zip(order, cs))}")
    edges = [-math.inf] + ss + [math.inf]
    slot = sum(c_h > c for c in cs)                     # slot i lies between state i-1 and state i
    slots = {slot}
    ties = [order[i] for i, c in enumerate(cs) if abs(c_h - c) <= tie + 1e-12]   # 1e-12: 0.53 − 0.51 is 0.020000000000000018
    for k in ties:
        i = order.index(k)
        slots |= {i, i + 1}
    lo_s, hi_s = min(slots), max(slots)
    bounds = [(min(edges[i], edges[i + 1]), max(edges[i], edges[i + 1])) for i in range(lo_s, hi_s + 1)]
    return {"c_H": c_h, "order_by_c": order, "c": dict(zip(order, cs)), "S": dict(zip(order, ss)),
            "slots": sorted(slots), "ties": ties,
            "monotone_S_in_c": bool(all(ss[i] < ss[i + 1] for i in range(len(ss) - 1))),
            "lo": min(b[0] for b in bounds), "hi": max(b[1] for b in bounds)}


def rank_rule(ci: Sequence[float], lo: float, hi: float) -> str:
    """S_H's CI inside [lo, hi] → "rank holds"; wholly outside → "rank broken"; otherwise "unclear"."""
    a, b = float(ci[0]), float(ci[1])
    if not (math.isfinite(a) and math.isfinite(b)) or a > b:
        raise C8ps3hRefused(f"CI {ci}")
    if lo <= a and b <= hi:
        return HOLDS
    if b < lo or a > hi:
        return BROKEN
    return UNCLEAR


def r_h(ok: bool, sH, S_E: float, sG=None) -> dict:
    """R_h: s3g's rule and bars (keeps ≥ 0.5 S_E, damps ≤ 0.1 S_E, graded otherwise; "robust" if both CI ends give
    the label) on the mean per-item S(XH − XH0); beside, D = S_H − S_G paired over items (the closest earlier state)."""
    sH = np.asarray(sH, float)
    if sH.ndim != 1 or not len(sH):
        raise C8ps3hRefused(f"S per item: shape {sH.shape}")
    keeps, damps = g.KEEPS_G * S_E, g.DAMPS_G * S_E
    SH = float(sH.mean())
    idx = v.boot_idx(len(sH))
    ci = v.ci_of(sH, idx)
    label = g._label(SH, keeps, damps) if ok else s1.CHECK_FAILED
    corners = {g._label(c, keeps, damps) for c in ci}
    out = {"R_h": label, "S_H": SH, "S_E": S_E, "keeps_at": keeps, "damps_at": damps, "ci_S_H": ci,
           "S_H_over_S_E": SH / S_E, "robust": bool(ok and corners == {label}), "corner_labels": sorted(corners)}
    if sG is not None:
        sG = np.asarray(sG, float)
        if sG.shape != sH.shape:
            raise C8ps3hRefused(f"S_G per item {sG.shape} against S_H's {sH.shape}")
        d = sH - sG
        dci = v.ci_of(d, idx)
        out.update({"S_H_minus_S_G": float(d.mean()), "ci_S_H_minus_S_G": dci,
                    "H_against_G": "above" if dci[0] > 0 else "below" if dci[1] < 0 else "not separated"})
    return out


# ---------------------------------------------------------------- checks

def _meta(run: str) -> dict:
    return json.loads((ROOTS[run] / "meta.json").read_text())


def _gate() -> dict:
    gp = ROOTS[REBUILD] / "gate.json"
    if not gp.exists():
        raise C8ps3hRefused(f"{gp}: no gate yet")
    gt = json.loads(gp.read_text())
    if gt.get("passed") is not True or gt.get("code") != tf.codes():
        raise C8ps3hRefused(f"{REBUILD}'s gate: passed {gt.get('passed')}, code {gt.get('code')}")
    if tf.file_sha256(ROOTS[REBUILD] / "state256.pt") != gt.get("state256_sha256"):
        raise C8ps3hRefused(f"{REBUILD}/state256.pt is not the state the gate passed")
    return gt


def check_rebuild() -> dict:
    """H256: done, not refused, A0's recipe, seed 5's order, its log covering 1–256 at A0's lr, its gate passing
    under this code on this exact state file."""
    from core import train_guard as tg
    from trackC_writeup import c8ps1e as se
    b = ROOTS[REBUILD]
    if tg.refusal(b) is not None or not (b / "done.json").exists() or not (b / "state256.pt").exists():
        raise C8ps3hRefused(f"{REBUILD} refused, not done, or without state256.pt")
    m = _meta(REBUILD)
    if m.get("seed_order") != tf.SEED_F or m.get("state") != "H" or m.get("from") != 0 or m.get("until") != tf.EARLY \
            or m.get("code") != tf.codes() or m.get("n_micro") != 512 or m.get("compile") is not True:
        raise C8ps3hRefused(f"{REBUILD}'s meta.json does not match the table: {json.dumps(m)[:300]}")
    lg = se._log(b)
    if sorted(lg) != list(range(1, tf.EARLY + 1)) \
            or any(not np.isclose(lg[s]["lr"], tf.lr_of(REBUILD, s), rtol=1e-9, atol=0) for s in lg):
        raise C8ps3hRefused(f"{REBUILD}: log or lr off its table")
    gt = _gate()
    return {"updates": len(lg), "gate": {k: gt[k] for k in ("checks", "sum_sqrt_v_ratio", "group_median_sqrt_v_ratio",
                                                              "loss_abs_diff", "state256_sha256") if k in gt}}


def check(run: str) -> dict:
    """An arm against its table (s3g's ``check``), plus the state digest the gate passed in its meta.json."""
    from core import train_guard as tg
    from trackC_writeup import c8pop_twin as tw
    from trackC_writeup import c8ps1e as se
    if run not in RUNS:
        raise C8ps3hRefused(f"run {run}")
    b = ROOTS[run]
    if tg.refusal(b) is not None:
        raise C8ps3hRefused(f"{run} was refused: {tg.refusal(b)}")
    if not (b / "done.json").exists():
        raise C8ps3hRefused(f"{run} has no done.json")
    s0 = tf.START[run]
    for s in (s0,) + STATES[run]:
        tg.check_readable(b, s)
    m = _meta(run)
    sw = m.get("swap") or {}
    if m.get("seed_order") != tv.SEED_ORDER or m.get("perm_sha256") != "f35f66d80f48" \
            or m.get("weights") != "A0_256" or m.get("opt_state") != f"{REBUILD}_256" \
            or m.get("high") != list(tf.HIGH[run]) or m.get("from") != s0 or m.get("until") != tf.UNTIL[run] \
            or not (sw.get("weights_bit_equal") and sw.get("mv_bit_equal")) or sw.get("opt_step") != [tf.EARLY]:
        raise C8ps3hRefused(f"{run}'s meta.json does not match its table: {json.dumps(m)[:400]}")
    if m.get("code") != tf.codes() or m.get("replay_code") != tf.codes():
        raise C8ps3hRefused(f"{run} was trained by other code: {m.get('code')}, {REBUILD}'s {m.get('replay_code')}")
    if m.get("state256_sha256") != _gate()["state256_sha256"]:
        raise C8ps3hRefused(f"{run} loaded state {str(m.get('state256_sha256'))[:12]}, not the gate's")
    lg = se._log(b)
    if sorted(lg) != list(range(s0 + 1, tf.UNTIL[run] + 1)):
        raise C8ps3hRefused(f"{run}'s log covers {min(lg)}–{max(lg)} ({len(lg)} updates)")
    bad = [s for s in lg if not np.isclose(lg[s]["lr"], tf.lr_of(run, s), rtol=1e-9, atol=0)]
    if bad:
        raise C8ps3hRefused(f"{run}: lr off its table at {bad[:5]}")
    res = {"run": run, "updates": len(lg), "swap": sw}
    ctl = CONTROL.get(run)
    if ctl is not None:
        lc = se._log(ROOTS[ctl])
        d0 = abs(lg[s0 + 1]["loss"] - lc[s0 + 1]["loss"])
        same0 = v._same_bytes(b / "ckpt" / f"step{s0}", ROOTS[ctl] / "ckpt" / f"step{s0}")
        last = STATES[run][-1]
        differ = not v._same_bytes(b / "ckpt" / f"step{last}", ROOTS[ctl] / "ckpt" / f"step{last}")
        if d0 > tw.LOSS0_TOL or not same0 or not differ:
            raise C8ps3hRefused(f"{run} against {ctl}: first loss differs by {d0:.2e}, start shared {same0}, "
                                f"end differs {differ}")
        res.update(control=ctl, first_loss_diff=d0, start_shared=same0, end_differs=differ)
    print(json.dumps({"check": "pass", **res}))
    return res


# ---------------------------------------------------------------- the prediction (before the arms)

def _arms_untouched() -> bool:
    return not any((ROOTS[r] / x).exists() for r in RUNS for x in ("meta.json", "train_log.jsonl", "resume.pt"))


def earlier_points() -> dict:
    """letter -> (c, S) for A, F, G: c from s3g's pinned beside_state.json, S from the three pinned reads."""
    b = _pinned(S3G_BESIDE)
    rg = _pinned(S3G_READ)
    rf = _pinned(g.S3F_READ[0])
    ra = _pinned(g.S3V_READ[0])
    score = b["rank"]["dir_cos"]["score"]
    S = {"A": ra["R_v"]["S_A"], "F": rf["R_f"]["S_F"], "G": rg["R_g"]["S_G"]}
    return {k: (float(score[BESIDE_KEY[k]]), float(S[k])) for k in ("A", "F", "G")}


def predict(a) -> int:
    """c_H and the predicted interval, written once to predict.json; refuses if either arm has started."""
    import torch
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_bk as bk
    from trackC_writeup import c8ps3f_beside as fb
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT).resolve():
        raise C8ps3hRefused(f"--out {out} is not {s1.DATA / OUT}")
    if (out / "predict.json").exists():
        raise C8ps3hRefused(f"{out / 'predict.json'} exists: the prediction is write-once")
    if not _arms_untouched():
        raise C8ps3hRefused("an arm has started: the design computes c_H before either arm trains")
    rb = check_rebuild()
    assert (ct.BETAS, ct.EPS) == ((fb.BETA1, fb.BETA2), fb.EPS)
    model = ct.build("cpu")
    names = fb.optimizer_names(model, ct.make_opt(model))
    group_of = lambda i: fb.group_of_name(names[i])      # noqa: E731
    sa = bk._moments("cpu")["state"]
    st = torch.load(ROOTS[REBUILD] / "state256.pt", map_location="cpu", weights_only=False)
    if int(st["step"]) != tf.EARLY:
        raise C8ps3hRefused(f"state256.pt at {st['step']}")
    comp = fb.compare(sa, st["opt"]["state"], group_of)
    c_h = c_of(comp)
    sqv = float(np.mean([x["sqrt_v_corr"] for x in comp.values() if isinstance(x, dict) and "sqrt_v_corr" in x]))
    pts = earlier_points()
    iv = predicted_interval(c_h, pts)
    body = {"design": DESIGN, "code": code_sha(), "rebuild": rb, "closeness_H": comp, "c_H": c_h,
            "sqrt_v_corr_H": sqv, "earlier": {k: {"c": c, "S": s} for k, (c, s) in pts.items()},
            "pins": {k: PIN_SHA[k][:12] for k in (S3G_READ, S3G_BESIDE, g.S3F_READ[0], g.S3V_READ[0])},
            "interval": iv, "arms_untouched": True}
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "predict.json.tmp"
    tmp.write_text(json.dumps(body, indent=1) + "\n")  # json-writer: the write-once prediction, read back by read
    if (out / "predict.json").exists() or not _arms_untouched():
        raise C8ps3hRefused("predict.json appeared, or an arm started, while predict ran")
    tmp.replace(out / "predict.json")
    print(json.dumps({"c_H": c_h, "sqrt_v_corr_H": sqv, "interval": [iv["lo"], iv["hi"]], "ties": iv["ties"],
                      "slots": iv["slots"], "order_by_c": iv["order_by_c"]}))
    return 0


def _predicted() -> dict:
    p = s1.DATA / OUT / "predict.json"
    if not p.exists():
        raise C8ps3hRefused("no predict.json: the rank rule has no prediction")
    body = json.loads(p.read_text())
    meta_t = min((ROOTS[r] / "meta.json").stat().st_mtime for r in RUNS)
    if p.stat().st_mtime > meta_t:
        raise C8ps3hRefused("predict.json is newer than an arm's meta.json: not written before the arms")
    return {**body, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


# ---------------------------------------------------------------- records and the read

def arm_records(a) -> int:
    """(p)'s and (n2)'s producer unchanged, at the run's four S states (s3g's ``arm_records`` for state H)."""
    from core import library
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn2 as n2
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    from trackC_writeup import c8pp as pp
    run = a.run
    if run not in RUNS:
        raise C8ps3hRefused(f"arm-records needs --run {'|'.join(RUNS)}")
    out = Path(a.out).resolve()
    if out != (s1.DATA / RECS[run]).resolve():
        raise C8ps3hRefused(f"--out {out} is not {s1.DATA / RECS[run]}")
    pp._ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ps3hRefused("the library's val prefix is not the one U1c read")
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
                print(f"first record populated: {run} {s} {it.key} n {rec['n']} e1c[0] {rec['e1c'][0]:.6f}",
                      flush=True)
                first = False
        del model
        torch.cuda.empty_cache()
    return 0


def _check_rec(r: dict, run: str, s: int, item_sha: str, f: Path) -> None:
    from trackC_writeup import c8pn2 as n2
    if r.get("code") != n2.code_sha() or r.get("deps") != n2.deps() or r.get("arm") != run \
            or r.get("step") != s or r.get("item_sha") != item_sha \
            or Path(r.get("source", "")).resolve() != (ROOTS[run] / "ckpt" / f"step{s}").resolve():
        raise C8ps3hRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def counts(arm: str, items, states: Sequence[int], taus=s1.TAUS) -> dict:
    """This unit's records, checked in full (s3g's ``counts(own=True)``)."""
    from trackC_writeup import c8pn2 as n2
    base = s1.DATA / RECS[arm]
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
        raise C8ps3hRefused(f"{rel}: split {r.get('split')}, k {r.get('k')}")
    x = r
    for k in key:
        x = x[k]
    m = r
    for k in mean_key:
        m = m[k]
    if len(x) != n or abs(float(np.mean(x)) - m) > 1e-9:
        raise C8ps3hRefused(f"{rel}: per-item S has {len(x)} items, mean {np.mean(x)} vs {m}")
    return x


def read(a) -> int:
    from core.records import write_record
    from trackC_writeup import c8pn2 as n2
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT).resolve():
        raise C8ps3hRefused(f"--out {out} is not {s1.DATA / OUT}")
    rb = check_rebuild()
    chk = {r: check(r) for r in RUNS}
    pr = _predicted()
    items = n2._items()
    cal = v.calibration(items)
    if not all(cal["checks"].values()):
        raise C8ps3hRefused(f"calibration failed: {cal['checks']}")
    t = s1.BAR_TAU
    sG = _per_item(S3G_READ, ("S", "G", t), ("R_g", "S_G"), len(items))
    c = {r: counts(r, items, STATES[r]) for r in RUNS}
    sH = v.s_of(c[RUNS[0]], c[RUNS[1]])
    rh = r_h(True, sH[t], cal["S_E"], sG)
    iv = pr["interval"]
    rank = {"label": rank_rule(rh["ci_S_H"], iv["lo"], iv["hi"]), "interval": [iv["lo"], iv["hi"]],
            "ci_S_H": rh["ci_S_H"], "c_H": pr["c_H"], "predict_sha256": pr["sha256"]}
    idx = v.boot_idx(len(items))
    own = v.s_of(c[RUNS[1]], cal["twin_early"])
    xh_t = v.s_of(c[RUNS[0]], cal["twin_early"])
    pts = {k: (x["c"], x["S"]) for k, x in pr["earlier"].items()} | {"H": (pr["c_H"], rh["S_H"])}
    sqv = {"H": pr["sqrt_v_corr_H"]}
    bs = _pinned(S3G_BESIDE)["rank"]["sqrt_v_corr"]["score"]
    sqv.update({k: float(bs[BESIDE_KEY[k]]) for k in ("A", "F", "G")})
    beside = {
        "S_all_taus": {k: float(np.mean(x)) for k, x in sH.items()},
        "XH0_minus_BK3": {"mean": float(np.mean(own[t])), "ci": v.ci_of(own[t], idx)},
        "XH_minus_BK3": {"mean": float(np.mean(xh_t[t])), "ci": v.ci_of(xh_t[t], idx)},
        "per_state": {r: {"states": list(STATES[r]), "mean_count": np.asarray(c[r][t]).mean(axis=0).tolist()}
                      for r in RUNS},
        "frac_items_pos": float((np.asarray(sH[t]) > 0).mean()),
        "four_states": {"S_over_S_E": {k: s / cal["S_E"] for k, (_, s) in pts.items()},
                        "dir_cos": {k: c_ for k, (c_, _) in pts.items()}, "sqrt_v_corr": sqv},
        "logs": _logs_beside(),
    }
    body = {"design": DESIGN, "code": code_sha(), "tau": t, "split": "val", "k": len(items),
            "rebuild": rb, "checks": chk, "calibration": cal["checks"], "R_h": rh, "rank": rank,
            "S": {"H": sH}, "beside": beside}
    write_record(out / "read.json", body, require=(("R_h", "ci_S_H"),),
                 allow_constant={"checks": "identical starts give equal first losses", "calibration": "booleans",
                                 "rebuild": "a run's own description",
                                 "R_h/ci_S_H": "every item's S_H equal gives a zero-width CI, a valid answer"})
    print(json.dumps({"R_h": rh["R_h"], "S_H": rh["S_H"], "ci": rh["ci_S_H"], "robust": rh["robust"],
                      "S_E": cal["S_E"], "rank": rank["label"], "interval": rank["interval"], "c_H": pr["c_H"],
                      "H_against_G": rh["H_against_G"], "S_L": cal["S_L"]}))
    return 0


def _logs_beside() -> dict:
    """Mean logged loss and pre-clip ‖g‖ over the window (257–272) and the 16 after (273–288) for the arms and
    the earlier states' arms, E and BK_3."""
    from trackC_writeup import c8ps1e as se
    out = {}
    for x in RUNS + ("XG_3", "XG0_3", "XF_3", "XF0_3", E, TWIN, "XA_3", "XA0_3"):
        lg = se._log(ROOTS[x])
        out[x] = {}
        for name, (lo, hi) in (("window", (257, 272)), ("after", (273, 288))):
            rows = [lg[s] for s in range(lo, hi + 1)]
            out[x][name] = {"loss": float(np.mean([r["loss"] for r in rows])),
                            "grad_norm": float(np.mean([r["grad_norm"] for r in rows]))}
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="c8ps3h")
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
