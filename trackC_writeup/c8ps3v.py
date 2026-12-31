"""
trackC_writeup/c8ps3v.py — C8′ (s3v): weights against Adam's state (`design-C8ps3v.md`).
The four swapped runs (``c8ps3v_train.py``) are checked against their recipe and each other, recorded
by (n2)'s producer unchanged at S's four states, and read as S(XA − XA0) at 288–352 and S(XB − XB0)
at 320–384 by `c8ps1`'s count. The calibration re-derives (p)'s pinned S for BKd158_3 and (p″)'s for
BKLd158_3 from their stored records with the same count, and refuses unless the late reference reads
≤ 0.50. ``r_v`` is the design's rule, pure (tested in `tests/test_trackC_c8ps3v.py`).

    export METS_DATA=/run/media/system/WDS_500/Mets/data; O="$METS_DATA/trackC/c8p/2026-12-09-s3v"
    python -m trackC_writeup.c8ps3v check --run XA_3                        # CPU
    python -m trackC_writeup.c8ps3v arm-records --run XA_3 --out "$O/arm"   # ≈ 4 GPU-min
    python -m trackC_writeup.c8ps3v read --out "$O"                         # CPU: R_v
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
from trackC_writeup import c8ps3v_train as tv

DESIGN = "trackC_writeup/design-C8ps3v.md"
RUNS = ("XA_3", "XA0_3", "XB_3", "XB0_3")
CONTROL = {"XA_3": "XA0_3", "XB_3": "XB0_3"}
E, L, TWIN, REPLAY = "BKd158_3", "BKLd158_3", "BK_3", tv.REPLAY
HDD = s1.HDD                                     # Mets_hdd_storage/c8p
ROOTS = {**{r: tv.ROOT / r for r in RUNS + (REPLAY,)}, E: HDD / "p" / E, L: HDD / "pp" / L,
         TWIN: HDD / "n2" / TWIN}
OUT = "trackC/c8p/2026-12-09-s3v"
FRESH = "trackC/c8p/2026-12-31-s3v"   # a re-read with its input set recorded (12-31); OUT stays the pinned record
RECS = {**{r: OUT + "/arm" for r in RUNS}, E: "trackC/c8p/2026-12-06-p", L: "trackC/c8p/2026-12-07-pp",
        TWIN: "trackC/c8p/2026-12-06-n2"}
EARLY4 = s1.STATES                               # 288, 304, 320, 352: offsets 32, 48, 64, 96 from 256
LATE4 = tuple(tv.LATE + o for o in (32, 48, 64, 96))   # 320, 336, 352, 384
STATES = {"XA_3": EARLY4, "XA0_3": EARLY4, "XB_3": LATE4, "XB0_3": LATE4}
P_S = ("trackC/c8p/2026-12-06-p/reading.json", "39d72f9dc72f")      # (p): BKd158_3's S at EARLY4
PP_S = ("trackC/c8p/2026-12-07-pp/reading.json", "b68cf78802c0")    # (p″): BKLd158_3's S at LATE4
CARRY_F, NONE_F = 0.5, 0.1
WEIGHTS, OPTS, BOTH, EITHER, GRADED = "the weights'", "the optimiser state's", "both needed", "either", "graded"
N_BOOT, SEED = 5000, 0


class C8ps3vRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8ps3v.py", "trackC_writeup/c8ps3v_train.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- the rule (pure)

def boot_idx(n: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def ci_of(x: Sequence[float], idx: np.ndarray) -> list:
    b = np.asarray(x, float)[idx].mean(axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def _label(SA: float, SB: float, carry: float, none: float) -> str:
    if SA >= carry and SB <= none:
        return WEIGHTS
    if SA <= none and SB >= carry:
        return OPTS
    if SA <= none and SB <= none:
        return BOTH
    if SA >= carry and SB >= carry:
        return EITHER
    return GRADED


def r_v(ok: bool, sA: Sequence[float], sB: Sequence[float], S_E: float) -> dict:
    """R_v (the design's table, first match wins) on the point means of the per-item S(XA − XA0) and
    S(XB − XB0); "robust" if every corner of the two CIs gives the same label."""
    sA, sB = np.asarray(sA, float), np.asarray(sB, float)
    if sA.shape != sB.shape or sA.ndim != 1 or not len(sA):
        raise C8ps3vRefused(f"S per item: shapes {sA.shape}, {sB.shape}")
    carry, none = CARRY_F * S_E, NONE_F * S_E
    SA, SB = float(sA.mean()), float(sB.mean())
    idx = boot_idx(len(sA))
    ca, cb = ci_of(sA, idx), ci_of(sB, idx)
    label = _label(SA, SB, carry, none) if ok else s1.CHECK_FAILED
    corners = {_label(a, b, carry, none) for a in ca for b in cb}
    return {"R_v": label, "S_A": SA, "S_B": SB, "S_E": S_E, "carry_at": carry, "none_at": none,
            "ci_S_A": ca, "ci_S_B": cb, "S_A_over_S_E": SA / S_E, "S_B_over_S_E": SB / S_E,
            "robust": bool(ok and corners == {label}), "corner_labels": sorted(corners)}


# ---------------------------------------------------------------- checks

def _meta(run: str) -> dict:
    return json.loads((ROOTS[run] / "meta.json").read_text())


def _same_bytes(a: Path, b: Path) -> bool:
    return (a / "model.safetensors").read_bytes() == (b / "model.safetensors").read_bytes()


def check(run: str) -> dict:
    """A run against its table: done, not refused, the recipe's fields, the swap exact (from its
    meta.json), lr exactly the table's at every logged update, its control sharing its start bytes
    and its first loss (and XB's start the replay's 288)."""
    from core import train_guard as tg
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8pop_twin as tw
    from trackC_writeup import c8ps1e as se
    if run not in RUNS:
        raise C8ps3vRefused(f"run {run}")
    b = ROOTS[run]
    if tg.refusal(b) is not None:
        raise C8ps3vRefused(f"{run} was refused: {tg.refusal(b)}")
    if not (b / "done.json").exists():
        raise C8ps3vRefused(f"{run} has no done.json")
    s0 = tv.START[run]
    for s in (s0,) + STATES[run]:
        tg.check_readable(b, s)
    m = _meta(run)
    sw = m.get("swap") or {}
    if m.get("seed_order") != tv.SEED_ORDER or m.get("perm_sha256") != "f35f66d80f48" \
            or m.get("weights") != tv.WEIGHTS[run] or m.get("opt_state") != tv.OPT[run] \
            or m.get("high") != list(tv.HIGH[run]) or m.get("from") != s0 or m.get("until") != tv.UNTIL[run] \
            or not (sw.get("weights_bit_equal") and sw.get("mv_bit_equal")) \
            or sw.get("opt_step") != [tv.OPT_STEP[tv.OPT[run]]]:
        raise C8ps3vRefused(f"{run}'s meta.json does not match its table: {json.dumps(m)[:400]}")
    # the trainer's code identity, for a completed run read directly and for the replay state an X run
    # imported (CodeRabbit on #478: the resume check does not cover either)
    if m.get("code") != tv.codes() or ("replay_code" in m and m["replay_code"] != tv.codes()):
        raise C8ps3vRefused(f"{run} was trained by other code: {m.get('code')}, replay {m.get('replay_code')}")
    lg = se._log(b)
    if sorted(lg) != list(range(s0 + 1, tv.UNTIL[run] + 1)):
        raise C8ps3vRefused(f"{run}'s log covers {min(lg)}–{max(lg)} ({len(lg)} updates)")
    bad = [s for s in lg if not np.isclose(lg[s]["lr"], tv.rate(run, s) * cp.PEAK, rtol=1e-9, atol=0)]
    if bad:
        raise C8ps3vRefused(f"{run}: lr off its table at {bad[:5]}")
    res = {"run": run, "updates": len(lg), "swap": sw}
    ctl = CONTROL.get(run)
    if ctl is not None:
        lc = se._log(ROOTS[ctl])
        d0 = abs(lg[s0 + 1]["loss"] - lc[s0 + 1]["loss"])
        same0 = _same_bytes(b / "ckpt" / f"step{s0}", ROOTS[ctl] / "ckpt" / f"step{s0}")
        last = STATES[run][-1]
        differ = not _same_bytes(b / "ckpt" / f"step{last}", ROOTS[ctl] / "ckpt" / f"step{last}")
        if d0 > tw.LOSS0_TOL or not same0 or not differ:
            raise C8ps3vRefused(f"{run} against {ctl}: first loss differs by {d0:.2e}, start shared {same0}, "
                                f"end differs {differ}")
        res.update(control=ctl, first_loss_diff=d0, start_shared=same0, end_differs=differ)
    if tv.WEIGHTS[run] == "T288":
        if not _same_bytes(b / "ckpt" / f"step{s0}", ROOTS[REPLAY] / "ckpt" / f"step{tv.LATE}"):
            raise C8ps3vRefused(f"{run}'s 288 is not the replay's")
        res["start_is_replay_288"] = True
    print(json.dumps({"check": "pass", **res}))
    return res


def check_replay() -> dict:
    """T288_3: the peak at 257–288, its first loss BK_3's; its 288 against BK_3's saved 288 and its v
    against (s2)'s v at 288, reported (GPU nondeterminism)."""
    from core import train_guard as tg
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8pop_twin as tw
    from trackC_writeup import c8ps1e as se
    from safetensors.numpy import load_file
    import torch
    b = ROOTS[REPLAY]
    if tg.refusal(b) is not None or not (b / "done.json").exists() or not (b / "state288.pt").exists():
        raise C8ps3vRefused(f"{REPLAY} refused, not done, or without state288.pt")
    lg, lt = se._log(b), se._log(ROOTS[TWIN])
    if sorted(lg) != list(range(257, 289)) or any(not np.isclose(lg[s]["lr"], cp.PEAK, rtol=1e-9, atol=0) for s in lg):
        raise C8ps3vRefused(f"{REPLAY}: log or lr off its table")
    d0 = abs(lg[257]["loss"] - lt[257]["loss"])
    if d0 > tw.LOSS0_TOL:
        raise C8ps3vRefused(f"{REPLAY}: loss at 257 differs from BK_3's by {d0:.2e}")
    w = {k: load_file(str(p / "model.safetensors")) for k, p in
         (("r288", b / "ckpt" / "step288"), ("t288", ROOTS[TWIN] / "ckpt" / "step288"),
          ("a256", b / "ckpt" / "step256"))}
    num = sum(float(((w["r288"][k].astype(np.float64) - w["t288"][k]) ** 2).sum()) for k in w["r288"])
    den = sum(float(((w["t288"][k].astype(np.float64) - w["a256"][k]) ** 2).sum()) for k in w["r288"])
    st = torch.load(b / "state288.pt", map_location="cpu", weights_only=False)
    v2 = load_file(str(HDD / "s2" / "T" / "moments" / "step288.safetensors"))
    names = list(st["model"].keys())
    vr = [st["opt"]["state"][i]["exp_avg_sq"].double().numpy() for i in sorted(st["opt"]["state"])]
    res = {"loss257_diff": d0, "w288_vs_BK3_over_step": (num / den) ** 0.5, "losses": len(lg)}
    if len(vr) == len(v2):
        tot = sum(float(np.sqrt(x).sum()) for x in vr)
        tot2 = sum(float(np.sqrt(v.astype(np.float64)).sum()) for v in v2.values())
        res["sum_sqrt_v_vs_s2_T"] = tot / tot2
    res["n_params"] = len(names)
    print(json.dumps({"check_replay": "pass", **res}))
    return res


# ---------------------------------------------------------------- records

def _check_rec(r: dict, run: str, s: int, item_sha: str, f: Path) -> None:
    from trackC_writeup import c8pn2 as n2
    if r.get("code") != n2.code_sha() or r.get("deps") != n2.deps() or r.get("arm") != run \
            or r.get("step") != s or r.get("item_sha") != item_sha \
            or Path(r.get("source", "")).resolve() != (ROOTS[run] / "ckpt" / f"step{s}").resolve():
        raise C8ps3vRefused(f"{f}: made under other code or producers, from another checkpoint or item")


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
        raise C8ps3vRefused(f"arm-records needs --run {'|'.join(RUNS)}")
    out = Path(a.out).resolve()
    if out != (s1.DATA / RECS[run]).resolve():
        raise C8ps3vRefused(f"--out {out} is not {s1.DATA / RECS[run]}")
    pp._ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ps3vRefused("the library's val prefix is not the one U1c read")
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
    """(items, len(states)) outside counts by `c8ps1.count_of`; this unit's records are checked in
    full, stored ones for arm, step and item."""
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


def s_of(cx: Mapping, cb: Mapping) -> dict:
    return {k: (np.asarray(cx[k]) - np.asarray(cb[k])).sum(axis=1).tolist() for k in cx}


def calibration(items) -> dict:
    """E and L against BK_3 by this reader's count reproduce (p)'s and (p″)'s pinned per-item S; L must
    read ≤ NONE_F × S_E. Returns the per-item S of each and the checks."""
    from trackC_writeup import c8po as co
    taus = list(s1.TAUS)
    pe, ppl = co._pinned(*P_S), co._pinned(*PP_S)
    bE, bL = counts(TWIN, items, EARLY4), counts(TWIN, items, LATE4)
    SE, SL = s_of(counts(E, items, EARLY4), bE), s_of(counts(L, items, LATE4), bL)
    t = s1.BAR_TAU
    S_E, S_L = float(np.mean(SE[t])), float(np.mean(SL[t]))
    checks = {"S_E_equals_p": all(SE[k] == pe["S"][E][k] for k in taus),
              "S_L_equals_pp": all(SL[k] == ppl["S"][L][k] for k in taus),
              "pp_offsets_32_96": ppl.get("offsets") == [32, 48, 64, 96],
              "S_L_reads_none": S_L <= NONE_F * S_E}
    return {"checks": checks, "S_E": S_E, "S_L": S_L, "SE": SE, "SL": SL, "twin_early": bE, "twin_late": bL}


def _logs_beside() -> dict:
    """Mean logged loss and pre-clip ‖g‖ over each run's 16-update window and the 16 after, beside its
    control's and its reference pair's (E and BK_3 over 257–288; L and BK_3 over 289–320)."""
    from trackC_writeup import c8ps1e as se
    out = {}
    for x, lo in (("XA_3", 257), ("XA0_3", 257), (E, 257), (TWIN, 257), ("XB_3", 289), ("XB0_3", 289), (L, 289)):
        lg = se._log(ROOTS[x])
        key = f"{x}@{lo}"
        out[key] = {}
        for name, (a, b) in (("window", (lo, lo + 15)), ("after", (lo + 16, lo + 31))):
            rows = [lg[s] for s in range(a, b + 1)]
            out[key][name] = {"loss": float(np.mean([r["loss"] for r in rows])),
                              "grad_norm": float(np.mean([r["grad_norm"] for r in rows]))}
    return out


def read(a) -> int:
    from core.records import write_record
    from trackC_writeup import c8pn2 as n2
    out = Path(a.out).resolve()
    if out not in ((s1.DATA / OUT).resolve(), (s1.DATA / FRESH).resolve()):
        raise C8ps3vRefused(f"--out {out} is neither {s1.DATA / OUT} nor {s1.DATA / FRESH}")
    if (out / "read.json").exists():   # the pinned record, or an earlier re-read: never written over
        raise C8ps3vRefused(f"{out / 'read.json'} exists; later units pin it by sha256. Move it aside by hand")
    from trackC_writeup.c8ps3p import inputs
    chk = {r: check(r) for r in RUNS}
    rep = check_replay()
    items = n2._items()
    cal = calibration(items)
    if not all(cal["checks"].values()):
        raise C8ps3vRefused(f"calibration failed: {cal['checks']}")
    c = {r: counts(r, items, STATES[r], own=True) for r in RUNS}
    sA, sB = s_of(c["XA_3"], c["XA0_3"]), s_of(c["XB_3"], c["XB0_3"])
    t = s1.BAR_TAU
    rv = r_v(True, sA[t], sB[t], cal["S_E"])
    idx = boot_idx(len(items))
    own_A, own_B = s_of(c["XA0_3"], cal["twin_early"]), s_of(c["XB0_3"], cal["twin_late"])
    xa_t, xb_t = s_of(c["XA_3"], cal["twin_early"]), s_of(c["XB_3"], cal["twin_late"])
    dA = np.asarray(sA[t], float) - np.asarray(cal["SE"][t], float)
    dB = np.asarray(sB[t], float) - np.asarray(cal["SL"][t], float)
    beside = {
        "S_all_taus": {"A": {k: float(np.mean(v)) for k, v in sA.items()},
                       "B": {k: float(np.mean(v)) for k, v in sB.items()}},
        "swap_own_excess": {"XA0_minus_BK3": float(np.mean(own_A[t])), "ci": ci_of(own_A[t], idx),
                            "XB0_minus_BK3": float(np.mean(own_B[t])), "ci_B": ci_of(own_B[t], idx)},
        "against_twin": {"XA_minus_BK3": float(np.mean(xa_t[t])), "XB_minus_BK3": float(np.mean(xb_t[t]))},
        "S_A_minus_S_E": float(dA.mean()), "ci_S_A_minus_S_E": ci_of(dA, idx),
        "S_B_minus_S_L": float(dB.mean()), "ci_S_B_minus_S_L": ci_of(dB, idx),
        "S_L": cal["S_L"],
        "per_state": {r: {"states": list(STATES[r]), "mean_count": np.asarray(c[r][t]).mean(axis=0).tolist()}
                      for r in RUNS},
        "frac_items_pos": {"A": float((np.asarray(sA[t]) > 0).mean()), "B": float((np.asarray(sB[t]) > 0).mean())},
        "logs": _logs_beside(),
    }
    body = {"design": DESIGN, "code": code_sha(), "inputs": inputs(items), "tau": t, "split": "val", "k": len(items),
            "checks": {r: chk[r] for r in RUNS}, "replay": rep, "calibration": cal["checks"],
            "R_v": rv, "S": {"A": sA, "B": sB}, "beside": beside}
    write_record(out / "read.json", body, require=(("R_v", "ci_S_A"),),
                 allow_constant={"checks": "identical starts give equal first losses", "calibration": "booleans",
                                 "replay": "a run's own description"})
    print(json.dumps({"R_v": rv["R_v"], "S_A": rv["S_A"], "S_B": rv["S_B"], "ci_A": rv["ci_S_A"],
                      "ci_B": rv["ci_S_B"], "robust": rv["robust"], "S_E": cal["S_E"], "S_L": cal["S_L"]}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="c8ps3v")
    ap.add_argument("cmd", choices=("check", "check-replay", "calibrate", "arm-records", "read"))
    ap.add_argument("--run", choices=RUNS)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "calibrate":                     # stored records only: no swapped run is read
        from trackC_writeup import c8pn2 as n2
        cal = calibration(n2._items())
        print(json.dumps({"checks": cal["checks"], "S_E": cal["S_E"], "S_L": cal["S_L"]}))
        return 0 if all(cal["checks"].values()) else 1
    if a.cmd == "check":
        check(a.run)
        return 0
    if a.cmd == "check-replay":
        check_replay()
        return 0
    return {"arm-records": arm_records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
