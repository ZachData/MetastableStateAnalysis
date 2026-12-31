"""
trackC_writeup/c8ps3g.py — C8′ (s3g): a foreign-but-matched Adam state (`design-C8ps3g.md`).
The rebuild G256 and the two arms (``c8ps3g_train.py``) are checked against their table, recorded by
(n2)'s producer unchanged at S's four states, and read as S(XG_3 − XG0_3) at 288–352 by `c8ps1`'s count.
The calibration is `c8ps3v`'s (E and L against BK_3 reproduce (p)'s and (p″)'s pinned S, L reads "none").
``r_g`` is the design's rule, pure (tested in `tests/test_trackC_c8ps3g.py`).

    export METS_DATA=/run/media/system/WDS_500/Mets/data; O="$METS_DATA/trackC/c8p/2026-12-14-s3g"
    python -m trackC_writeup.c8ps3g check --run XG_3                        # CPU
    python -m trackC_writeup.c8ps3g arm-records --run XG_3 --out "$O/arm"   # ≈ 4 GPU-min
    python -m trackC_writeup.c8ps3g arm-records --run XG0_3 --out "$O/arm"  # the flat control too (both arms trained first)
    python -m trackC_writeup.c8ps3g read --out "$O"                         # CPU: R_g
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
from trackC_writeup import c8ps3g_train as tf
from trackC_writeup import c8ps3v as v
from trackC_writeup import c8ps3v_train as tv

DESIGN = "trackC_writeup/design-C8ps3g.md"
RUNS = ("XG_3", "XG0_3")
CONTROL = {"XG_3": "XG0_3"}
E, TWIN, REBUILD = v.E, v.TWIN, tf.REBUILD
S3F_ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/s3f")      # the first foreign state's runs (logs, beside)
STATES = {r: v.EARLY4 for r in RUNS}                    # 288, 304, 320, 352: offsets 32, 48, 64, 96 from 256
ROOTS = {**{r: tf.ROOT / r for r in RUNS + (REBUILD,)}, E: v.ROOTS[E], TWIN: v.ROOTS[TWIN],
         "XA_3": v.ROOTS["XA_3"], "XA0_3": v.ROOTS["XA0_3"],
         "XF_3": S3F_ROOT / "XF_3", "XF0_3": S3F_ROOT / "XF0_3"}
OUT = "trackC/c8p/2026-12-14-s3g"
FRESH = "trackC/c8p/2026-12-31-s3g"   # a re-read with its input set recorded (12-31); OUT stays the pinned record
RECS = {**{r: OUT + "/arm" for r in RUNS}, E: v.RECS[E], TWIN: v.RECS[TWIN]}
S3V_READ = ("trackC/c8p/2026-12-09-s3v/read.json", "S_A pinned: XA's S (design: 0.46)")
S3F_READ = ("trackC/c8p/2026-12-12-s3f/read.json", "S_F pinned: XF's S (0.97, the first foreign state)")
# full sha256 of the two pinned reads: the paired bootstrap pairs items by position, so a file with the same values
# reordered would pass the mean check and pair unrelated items (CodeRabbit on #484)
PIN_SHA = {S3V_READ[0]: "c306b89b89355950cc20e87b20790a9e8e4c3a7e3538b8259c37c8d45fb91f98",
           S3F_READ[0]: "4ec7d20299211b28ee5b4670de58bade0ecf7f91317e3de2817c604d1a08cd18"}


def _pinned_bytes(rel: str) -> dict:
    """The pinned read, parsed from the bytes whose full digest was checked."""
    raw = (s1.DATA / rel).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN_SHA[rel]:
        raise C8ps3gRefused(f"{rel} is not the pinned read {PIN_SHA[rel][:12]}")
    return json.loads(raw)
KEEPS_G, DAMPS_G = 0.5, 0.1
KEEPS, DAMPS, GRADED = "keeps", "damps", "graded"


class C8ps3gRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8ps3g.py", "trackC_writeup/c8ps3g_train.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- the rule (pure)

def _label(SF: float, keeps: float, damps: float) -> str:
    if SF >= keeps:
        return KEEPS
    if SF <= damps:
        return DAMPS
    return GRADED


def r_g(ok: bool, sG, S_E: float, S_A: Optional[float] = None, sF=None) -> dict:
    """R_g (the design's table, first match wins) on the point mean of the per-item S(XG − XG0); "robust"
    if both ends of the CI give the same label.  With ``sF`` (the first foreign state's per-item S, same items)
    it also reads the second state against the first: D = S_G − S_F paired over items; "separated" if D's CI
    excludes 0; ``agrees`` = same label and not separated (design "The read": 0.19 is typical of matched
    foreign states of this age only if the second state agrees)."""
    sG = np.asarray(sG, float)
    if sG.ndim != 1 or not len(sG):
        raise C8ps3gRefused(f"S per item: shape {sG.shape}")
    keeps, damps = KEEPS_G * S_E, DAMPS_G * S_E
    SG = float(sG.mean())
    idx = v.boot_idx(len(sG))
    ci = v.ci_of(sG, idx)
    label = _label(SG, keeps, damps) if ok else s1.CHECK_FAILED
    corners = {_label(c, keeps, damps) for c in ci}
    out = {"R_g": label, "S_G": SG, "S_E": S_E, "keeps_at": keeps, "damps_at": damps, "ci_S_G": ci,
           "S_G_over_S_E": SG / S_E, "robust": bool(ok and corners == {label}), "corner_labels": sorted(corners)}
    if S_A is not None:
        out["S_A"], out["S_A_over_S_E"] = S_A, S_A / S_E
    if sF is not None:
        sF = np.asarray(sF, float)
        if sF.shape != sG.shape:
            raise C8ps3gRefused(f"S_F per item {sF.shape} against S_G's {sG.shape}")
        d = sG - sF
        dci = v.ci_of(d, idx)
        sep = "above" if dci[0] > 0 else "below" if dci[1] < 0 else "not separated"
        lab_f = _label(float(sF.mean()), keeps, damps)
        out.update({"S_F": float(sF.mean()), "label_F": lab_f, "S_G_minus_S_F": float(d.mean()),
                    "ci_S_G_minus_S_F": dci, "G_against_F": sep,
                    "agrees": bool(ok and label == lab_f and sep == "not separated")})
    return out


# ---------------------------------------------------------------- checks

def _meta(run: str) -> dict:
    return json.loads((ROOTS[run] / "meta.json").read_text())


def check_rebuild() -> dict:
    """G256: done, not refused, A0's recipe, G256's order, its log covering 1–256 at A0's lr, its gate
    passing, and the gate recorded under this code."""
    from core import train_guard as tg
    from trackC_writeup import c8ps1e as se
    b = ROOTS[REBUILD]
    if tg.refusal(b) is not None or not (b / "done.json").exists() or not (b / "state256.pt").exists():
        raise C8ps3gRefused(f"{REBUILD} refused, not done, or without state256.pt")
    m = _meta(REBUILD)
    if m.get("seed_order") != tf.SEED_F or m.get("from") != 0 or m.get("until") != tf.EARLY \
            or m.get("code") != tf.codes() or m.get("n_micro") != 512 or m.get("compile") is not True:
        raise C8ps3gRefused(f"{REBUILD}'s meta.json does not match the table: {json.dumps(m)[:300]}")
    lg = se._log(b)
    if sorted(lg) != list(range(1, tf.EARLY + 1)) \
            or any(not np.isclose(lg[s]["lr"], tf.lr_of(REBUILD, s), rtol=1e-9, atol=0) for s in lg):
        raise C8ps3gRefused(f"{REBUILD}: log or lr off its table")
    g = json.loads((b / "gate.json").read_text())
    if g.get("passed") is not True or g.get("code") != tf.codes():
        raise C8ps3gRefused(f"{REBUILD}'s gate: passed {g.get('passed')}, code {g.get('code')}")
    return {"updates": len(lg), "gate": {k: g[k] for k in ("checks", "sum_sqrt_v_ratio",
                                                            "group_median_sqrt_v_ratio", "loss_abs_diff", "beside")}}


def check(run: str) -> dict:
    """An arm against its table: done, not refused, the recipe's fields, the swap exact and G256's, lr
    exactly the table's, its control sharing its start bytes and first loss and differing at the end."""
    from core import train_guard as tg
    from trackC_writeup import c8pop_twin as tw
    from trackC_writeup import c8ps1e as se
    if run not in RUNS:
        raise C8ps3gRefused(f"run {run}")
    b = ROOTS[run]
    if tg.refusal(b) is not None:
        raise C8ps3gRefused(f"{run} was refused: {tg.refusal(b)}")
    if not (b / "done.json").exists():
        raise C8ps3gRefused(f"{run} has no done.json")
    s0 = tf.START[run]
    for s in (s0,) + STATES[run]:
        tg.check_readable(b, s)
    m = _meta(run)
    sw = m.get("swap") or {}
    if m.get("seed_order") != tv.SEED_ORDER or m.get("perm_sha256") != "f35f66d80f48" \
            or m.get("weights") != "A0_256" or m.get("opt_state") != "G256_256" \
            or m.get("high") != list(tf.HIGH[run]) or m.get("from") != s0 or m.get("until") != tf.UNTIL[run] \
            or not (sw.get("weights_bit_equal") and sw.get("mv_bit_equal")) or sw.get("opt_step") != [tf.EARLY]:
        raise C8ps3gRefused(f"{run}'s meta.json does not match its table: {json.dumps(m)[:400]}")
    if m.get("code") != tf.codes() or m.get("replay_code") != tf.codes():
        raise C8ps3gRefused(f"{run} was trained by other code: {m.get('code')}, G256's {m.get('replay_code')}")
    lg = se._log(b)
    if sorted(lg) != list(range(s0 + 1, tf.UNTIL[run] + 1)):
        raise C8ps3gRefused(f"{run}'s log covers {min(lg)}–{max(lg)} ({len(lg)} updates)")
    bad = [s for s in lg if not np.isclose(lg[s]["lr"], tf.lr_of(run, s), rtol=1e-9, atol=0)]
    if bad:
        raise C8ps3gRefused(f"{run}: lr off its table at {bad[:5]}")
    res = {"run": run, "updates": len(lg), "swap": sw}
    ctl = CONTROL.get(run)
    if ctl is not None:
        lc = se._log(ROOTS[ctl])
        d0 = abs(lg[s0 + 1]["loss"] - lc[s0 + 1]["loss"])
        same0 = v._same_bytes(b / "ckpt" / f"step{s0}", ROOTS[ctl] / "ckpt" / f"step{s0}")
        last = STATES[run][-1]
        differ = not v._same_bytes(b / "ckpt" / f"step{last}", ROOTS[ctl] / "ckpt" / f"step{last}")
        if d0 > tw.LOSS0_TOL or not same0 or not differ:
            raise C8ps3gRefused(f"{run} against {ctl}: first loss differs by {d0:.2e}, start shared {same0}, "
                                f"end differs {differ}")
        res.update(control=ctl, first_loss_diff=d0, start_shared=same0, end_differs=differ)
    print(json.dumps({"check": "pass", **res}))
    return res


# ---------------------------------------------------------------- records

def _check_rec(r: dict, run: str, s: int, item_sha: str, f: Path) -> None:
    from trackC_writeup import c8pn2 as n2
    if r.get("code") != n2.code_sha() or r.get("deps") != n2.deps() or r.get("arm") != run \
            or r.get("step") != s or r.get("item_sha") != item_sha \
            or Path(r.get("source", "")).resolve() != (ROOTS[run] / "ckpt" / f"step{s}").resolve():
        raise C8ps3gRefused(f"{f}: made under other code or producers, from another checkpoint or item")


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
        raise C8ps3gRefused(f"arm-records needs --run {'|'.join(RUNS)}")
    out = Path(a.out).resolve()
    if out != (s1.DATA / RECS[run]).resolve():
        raise C8ps3gRefused(f"--out {out} is not {s1.DATA / RECS[run]}")
    pp._ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ps3gRefused("the library's val prefix is not the one U1c read")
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


# ---------------------------------------------------------------- the read

def counts(arm: str, items, states: Sequence[int], taus=s1.TAUS, own: bool = False) -> dict:
    """(items, len(states)) outside counts by `c8ps1.count_of`; this unit's records are checked in full
    (``own``), stored ones (E, BK_3) for arm, step and item."""
    from trackC_writeup import c8pn2 as n2
    from trackC_writeup import c8ps1e as se
    base = s1.DATA / RECS[arm]
    c = {k: np.zeros((len(items), len(states)), int) for k in taus}
    for j, it in enumerate(items):
        for i, s in enumerate(states):
            if own:
                f = n2.rec_path(base, arm, s, it.key)
                r = json.loads(f.read_text())
                _check_rec(r, arm, s, it.sha256, f)
            else:
                r = se._stored_at(base, arm, s, it)
            for k in taus:
                c[k][j, i] = s1.count_of(r["e1c"], k)
    return c


def _pinned_xa(items_n: int) -> dict:
    """(s3v)'s XA S per item (its read.json), for S_A and the paired difference S_G − S_A."""
    rel, _ = S3V_READ
    r = _pinned_bytes(rel)
    t = s1.BAR_TAU
    if r.get("split") != "val" or r.get("k") != items_n:                                  # the same items, in n2._items()'s order
        raise C8ps3gRefused(f"(s3v)'s read is on split {r.get('split')}, k {r.get('k')}")
    sA = r["S"]["A"][t]
    if len(sA) != items_n or abs(float(np.mean(sA)) - r["R_v"]["S_A"]) > 1e-9:
        raise C8ps3gRefused(f"(s3v)'s per-item S has {len(sA)} items, mean {np.mean(sA)} vs {r['R_v']['S_A']}")
    return {"S_A": float(np.mean(sA)), "per_item": sA}


def _pinned_xf(items_n: int) -> dict:
    """(s3f)'s XF S per item (its read.json), for the paired difference S_G − S_F."""
    rel, _ = S3F_READ
    r = _pinned_bytes(rel)
    if r.get("split") != "val" or r.get("k") != items_n or r.get("tau") != s1.BAR_TAU:      # the same items, in n2._items()'s order
        raise C8ps3gRefused(f"(s3f)'s read is on split {r.get('split')}, k {r.get('k')}, tau {r.get('tau')}")
    sF = r["S"]["F"][s1.BAR_TAU]
    if len(sF) != items_n or abs(float(np.mean(sF)) - r["R_f"]["S_F"]) > 1e-9:
        raise C8ps3gRefused(f"(s3f)'s per-item S has {len(sF)} items, mean {np.mean(sF)} vs {r['R_f']['S_F']}")
    return {"S_F": float(np.mean(sF)), "per_item": sF}


def _logs_beside() -> dict:
    """Mean logged loss and pre-clip ‖g‖ over each run's 16-update window and the 16 after (257–272, 273–288),
    for XG_3, XG0_3, XF_3, XF0_3, E, BK_3, XA_3, XA0_3."""
    from trackC_writeup import c8ps1e as se
    out = {}
    for x in ("XG_3", "XG0_3", "XF_3", "XF0_3", E, TWIN, "XA_3", "XA0_3"):
        lg = se._log(ROOTS[x])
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
        raise C8ps3gRefused(f"--out {out} is neither {s1.DATA / OUT} nor {s1.DATA / FRESH}")
    if (out / "read.json").exists():   # the pinned record, or an earlier re-read: never written over
        raise C8ps3gRefused(f"{out / 'read.json'} exists; later units pin it by sha256. Move it aside by hand")
    from trackC_writeup.c8ps3p import inputs
    rb = check_rebuild()
    chk = {r: check(r) for r in RUNS}
    items = n2._items()
    cal = v.calibration(items)
    if not all(cal["checks"].values()):
        raise C8ps3gRefused(f"calibration failed: {cal['checks']}")
    xa = _pinned_xa(len(items))
    xf = _pinned_xf(len(items))
    c = {r: counts(r, items, STATES[r], own=True) for r in RUNS}
    sG = v.s_of(c["XG_3"], c["XG0_3"])
    t = s1.BAR_TAU
    rf = r_g(True, sG[t], cal["S_E"], xa["S_A"], xf["per_item"])
    idx = v.boot_idx(len(items))
    own_G = v.s_of(c["XG0_3"], cal["twin_early"])
    xg_t = v.s_of(c["XG_3"], cal["twin_early"])
    dA = np.asarray(sG[t], float) - np.asarray(xa["per_item"], float)
    beside = {
        "S_all_taus": {k: float(np.mean(x)) for k, x in sG.items()},
        "swap_own_excess": {"XG0_minus_BK3": float(np.mean(own_G[t])), "ci": v.ci_of(own_G[t], idx)},
        "against_twin": {"XG_minus_BK3": float(np.mean(xg_t[t]))},
        "S_G_minus_S_A": float(dA.mean()), "ci_S_G_minus_S_A": v.ci_of(dA, idx),
        "per_state": {r: {"states": list(STATES[r]), "mean_count": np.asarray(c[r][t]).mean(axis=0).tolist()}
                      for r in RUNS},
        "frac_items_pos": float((np.asarray(sG[t]) > 0).mean()),
        "logs": _logs_beside(),
    }
    body = {"design": DESIGN, "code": code_sha(), "inputs": inputs(items), "tau": t, "split": "val", "k": len(items),
            "rebuild": rb, "checks": {r: chk[r] for r in RUNS}, "calibration": cal["checks"],
            "R_g": rf, "S": {"G": sG}, "beside": beside}
    write_record(out / "read.json", body, require=(("R_g", "ci_S_G"),),
                 allow_constant={"checks": "identical starts give equal first losses", "calibration": "booleans",
                                 "rebuild": "a run's own description",
                                 # every item's S_G equal (e.g. all 0) is a valid answer (CodeRabbit on #484)
                                 "R_g/ci_S_G": "every item's S_G equal gives a zero-width CI, a valid answer"})
    print(json.dumps({"R_g": rf["R_g"], "S_G": rf["S_G"], "ci": rf["ci_S_G"], "robust": rf["robust"],
                      "S_E": cal["S_E"], "S_A": xa["S_A"], "S_F": xf["S_F"], "G_against_F": rf["G_against_F"],
                      "agrees": rf["agrees"], "S_L": cal["S_L"]}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="c8ps3g")
    ap.add_argument("cmd", choices=("check", "check-rebuild", "calibrate", "arm-records", "read"))
    ap.add_argument("--run", choices=RUNS)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "calibrate":                     # stored records only: no foreign-state run is read
        from trackC_writeup import c8pn2 as n2
        cal = v.calibration(n2._items())
        print(json.dumps({"checks": cal["checks"], "S_E": cal["S_E"], "S_L": cal["S_L"]}))
        return 0 if all(cal["checks"].values()) else 1
    if a.cmd == "check":
        check(a.run)
        return 0
    if a.cmd == "check-rebuild":
        print(json.dumps(check_rebuild()))
        return 0
    return {"arm-records": arm_records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
