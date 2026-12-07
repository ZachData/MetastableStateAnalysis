"""
trackC_writeup/c8pppp.py — C8′ (p″)'s records and read (`design-C8pppp.md`, rules `c8pppp_rules.py`).

Records come from (n2)'s producer unchanged (``c8pn2._record``: each record carries ``c8pn2``'s code
hash and producers), so they are checked against (n2)'s ``ka.json`` and are comparable with BK_3's
and BKL_3's records by construction. The read re-derives (n2)'s pinned reading from (n2)'s records and
(p)'s BKd158_3 S from (p)'s records before it reads anything new. A new arm the guard refused
(diverged) has no records and is read as refused.

    python -m trackC_writeup.c8pppp records --out <dir> --arms BKLd158_3     # ≈ 10 GPU-min an arm
    python -m trackC_writeup.c8pppp read --out <dir>                         # CPU seconds
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from core import train_guard as tg
from trackA_force.a1a import REPO
from trackC_writeup import c8pn2 as n2
from trackC_writeup import c8pp as pp
from trackC_writeup import c8pppp_rules as rq4
from trackC_writeup import c8pppp_train as tq

DATA = n2.DATA
P_OUT = DATA / "trackC/c8p/2026-12-06-p"
P_READING_SHA = "39d72f9dc72f"


class C8ppppRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8pppp.py", "trackC_writeup/c8pppp_rules.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def arm_root(arm: str) -> Path:
    if arm in tq.ARMS:
        return tq.ROOT / arm
    return pp.arm_root(arm)


def states(arm: str):
    """A new late arm is read at BKL_3's six states (312–384)."""
    if arm not in tq.ARMS:
        raise C8ppppRefused(f"arm {arm}")
    return tuple(n2.states("BKL_3"))


def refused(arm: str) -> bool:
    return tg.refusal(arm_root(arm)) is not None


def _check_rec(r: dict, arm: str, s: int, item_sha: str, f: Path) -> None:
    if r.get("code") != n2.code_sha() or r.get("deps") != n2.deps() or r.get("arm") != arm or r.get("step") != s \
            or Path(r.get("source", "")).resolve() != (arm_root(arm) / "ckpt" / f"step{s}").resolve() \
            or r.get("item_sha") != item_sha:
        raise C8ppppRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def records(a) -> int:
    from core import library
    from trackC_writeup import c8pm as cm
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    out = Path(a.out).resolve()
    pp._ka_ok()
    u1c = co._pinned(rn.U1C, rn.U1C_SHA)
    if library.library_hash("val", rn.K) != u1c["inputs"]["library_hash"]:
        raise C8ppppRefused("the library's val prefix is not the one U1c read")
    for arm in a.arms:
        if refused(arm):
            raise C8ppppRefused(f"{arm} was refused by its guard: it has no records (read as refused)")
        for s in states(arm):
            tg.check_readable(arm_root(arm), s)
    items = n2._items()
    torch, device, tok, cr = cm._setup()
    first = True
    for arm in a.arms:
        for s in states(arm):
            for it in items:
                f = n2.rec_path(out, arm, s, it.key)
                if f.exists():
                    _check_rec(json.loads(f.read_text()), arm, s, it.sha256, f)
            todo = [it for it in items if not n2.rec_path(out, arm, s, it.key).exists()]
            if not todo:
                continue
            ck = arm_root(arm) / "ckpt" / f"step{s}"
            model = cr.load_local(ck, device)
            n_states = model.config.num_hidden_layers + 1
            for it in todo:
                rec = n2._record(model, tok, device, it, arm, s, ck, n_states)
                f = n2.rec_path(out, arm, s, it.key)
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec) + "\n")  # json-writer: one forward pass's raw record, read back by read
                os.replace(tmp, f)
                if first:
                    print(f"first record populated: {arm} {s} {it.key} n {rec['n']} e1c[0] {rec['e1c'][0]:.6f}",
                          flush=True)
                    first = False
            del model
            torch.cuda.empty_cache()
    return 0


def counts_new(out: Path, arms, items, taus) -> dict:
    """Per-state outside counts (items, 6) of the new late arms read, from this unit's records."""
    from core.metrics import energy_violation_severity
    from trackC_writeup import c8pk_rules as pk
    res = {}
    for arm in arms:
        st = states(arm)
        for s in st:
            tg.check_readable(arm_root(arm), s)
        c = {k: np.zeros((len(items), len(st)), int) for k in taus}
        for j, it in enumerate(items):
            for i, s in enumerate(st):
                f = n2.rec_path(out, arm, s, it.key)
                r = json.loads(f.read_text())
                _check_rec(r, arm, s, it.sha256, f)
                for k in taus:
                    vio = np.zeros((1, len(r["e1c"]) - 1), int)
                    for layer in energy_violation_severity(list(r["e1c"]), rel_tol=float(k))["violation_layers"]:
                        vio[0, layer - 1] = 1
                    c[k][j, i] = int(pk.outside_count(vio)[0])
        res[arm] = c
    return res


def twins(arms) -> dict:
    """Each new arm shares BK_3's start and order, and runs at factor × peak over 289–304 only."""
    from trackC_writeup import c8pop as cp
    from trackC_writeup import c8pop_twin as tw
    bk = n2._log(arm_root("BK_3"))
    bk_perm = json.loads((arm_root("BK_3") / "meta.json").read_text())["perm_sha256"]
    out = {}
    for arm in arms:
        root = arm_root(arm)
        meta, hook = json.loads((root / "meta.json").read_text()), json.loads((root / "hook.json").read_text())
        if list(meta.get("init", [])[:2]) != ["A0", 256] or meta.get("seed_order") != tq.SEED_ORDER3 \
                or meta["perm_sha256"] != hook["perm_sha256"] or meta["perm_sha256"] != bk_perm:
            raise C8ppppRefused(f"{arm}: init {meta.get('init')}, seed {meta.get('seed_order')}, order "
                                f"{meta['perm_sha256']} (BK_3's {bk_perm})")
        lg = n2._log(root)
        # a run refused at its first update logs none (CodeRabbit on #470): it reaches the refusal
        last = tq.until(arm) if not refused(arm) else max(lg, default=256)
        if sorted(lg) != list(range(257, last + 1)):
            raise C8ppppRefused(f"{arm}: log does not cover 257–{last}")
        d0 = abs(lg[257]["loss"] - bk[257]["loss"]) if 257 in lg else None
        if d0 is not None and d0 > tw.LOSS0_TOL:
            raise C8ppppRefused(f"{arm}: loss at 257 differs from BK_3's by {d0:.2e}")
        want = {s: tq.rate(arm, s) * cp.PEAK for s in lg}
        bad = [s for s in lg if not np.isclose(lg[s]["lr"], want[s], rtol=1e-9, atol=0)]
        if bad:
            raise C8ppppRefused(f"{arm}: lr not factor × peak over 289–304 and the peak elsewhere, at {bad[:5]}")
        out[arm] = {"loss257_diff": d0, "window_lr": lg[289]["lr"] if 289 in lg else None,
                    "perm_sha256": meta["perm_sha256"], "refused": refused(arm), "last_logged": last}
    return out


def _bump(arm: str, onset: int, lo: int, hi: int, bk: dict) -> Optional[float]:
    lg = {s: r["loss"] for s, r in n2._log(arm_root(arm)).items()}
    st = [s for s in range(onset + lo, onset + hi + 1) if s in lg and s in bk]
    return float(np.mean([lg[s] - bk[s] for s in st])) if st else None


def dose_landed(arms) -> tuple:
    """Each new late arm's logged loss minus BK_3's over 289–304 exceeds BKL_3's."""
    bk = {s: r["loss"] for s, r in n2._log(arm_root("BK_3")).items()}
    ref = _bump("BKL_3", 288, 1, 16, bk)
    got = {a: _bump(a, 288, 1, 16, bk) for a in arms}
    return all(v is not None and v > ref for v in got.values()), {"BKL_3": ref, **got}


def _loss_excess(arms) -> dict:
    """(q) on both ladders, described only: logged loss minus BK_3's over (o′)'s spans from each onset."""
    from trackC_writeup import c8pop as cp
    bk = {s: r["loss"] for s, r in n2._log(arm_root("BK_3")).items()}
    early = ("BKM_3", "BKd146_3", "BKup_3", "BKd158_3")
    out = {}
    for arm, onset in [(a, 256) for a in early] + [(a, 288) for a in ("BKL_3",) + tuple(arms)]:
        row = {}
        for lo, hi in cp.Q_SPANS:
            v = _bump(arm, onset, lo, hi, bk)
            if v is not None:
                row[f"+{lo}..+{hi}"] = v
        out[arm] = {"onset": onset, **row}
    return out


def p_reread(items, taus, E_p158) -> tuple:
    """(p)'s pinned reading's S for BKd158_3 against this reader's."""
    from trackC_writeup import c8po as co
    pinned = co._pinned(str((P_OUT / "reading.json").relative_to(DATA)), P_READING_SHA)
    ours = {k: np.asarray(E_p158[k], float).sum(axis=1).tolist() for k in taus}
    return ours == pinned["S"]["BKd158_3"], {k: float(np.mean(v)) for k, v in ours.items()}


def read(a) -> int:
    from core import library
    from core.records import write_record
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8pop_rules as rp
    from trackC_writeup import c8popp_rules as rq
    out = Path(a.out).resolve()
    pp._ka_ok()
    items = library.load("val", rn.K, context="C8′ (p″) read")
    taus = list(rq4.TAUS)
    ref = {arm: refused(arm) for arm in tq.ARMS}
    read_new = tuple(arm for arm in tq.ARMS if not ref[arm])
    tw = twins(tq.ARMS)
    C3, CB3, n2_ok, n2_re = pp.n2_reread(items, taus)
    cb = rq.bk_cols(CB3)
    Cp = pp.counts_new(P_OUT, items, taus)
    Cn = counts_new(out, read_new, items, taus)
    # late arms are read at BKL's six states, so (o′)'s excess reads them as "BKL"; the early arm as "BKM"
    E = {"BKL_3": {k: rp.excess({"BKL": C3["BKL_3"]}, cb, "BKL", k) for k in taus},
         rq4.EARLY_MATCH: {k: rp.excess({"BKM": Cp[rq4.EARLY_MATCH]}, cb, "BKM", k) for k in taus},
         **{arm: {k: rp.excess({"BKL": c}, cb, "BKL", k) for k in taus} for arm, c in Cn.items()}}
    p_ok, p_re = p_reread(items, taus, E[rq4.EARLY_MATCH])
    dose_ok, bumps = dose_landed(read_new)
    res = rq4.read(E, ref, n2_ok, p_ok, dose_ok, taus)
    body = {"design": "trackC_writeup/design-C8pppp.md", "rules": rq4.code_sha(), "code": code_sha(),
            "producer": {"c8pn2": n2.code_sha(), "deps": n2.deps()}, "n2_reading": pp.N2_READING_SHA,
            "n2_reread": n2_re, "p_reading": P_READING_SHA, "p_reread": p_re, "split": "val", "k": rn.K,
            "library_hash": library.library_hash("val", rn.K), "gated": taus, "root": str(tq.ROOT),
            "twins": tw, "refused": ref, "dose_bumps_289_304": bumps,
            "S": {arm: {k: rq4.s_of(E, arm, k).tolist() for k in taus} for arm in E},
            **res, "q_losses": _loss_excess(read_new)}
    # ``S`` always holds BKL_3's and BKd158_3's numbers; ``presence`` holds none when both new arms are
    # refused, a valid reading (CodeRabbit on #470)
    write_record(out / "reading.json", body, require=(("S",),),
                 allow_constant={"twins": "identical starts give 0 at 257"})
    print(json.dumps({"pass": res["pass"], "R_pp": res["R_pp"], "R_match": res["R_match"],
                      "checks": res["checks"]["checks"], "known": res["checks"]["known"],
                      "presence": {arm: [p.get("cell"), round(p["mean_at_bar"], 3) if "mean_at_bar" in p else None,
                                         p["class"]] for arm, p in res["presence"].items()}}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8pppp")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("records", "read"):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
        if name == "records":
            q.add_argument("--arms", nargs="+", required=True, choices=tq.ARMS)
    a = ap.parse_args(argv)
    return {"records": records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
