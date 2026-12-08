"""
trackC_writeup/c8pwarm.py — C8′ (warm): BKO, A0's 256 continued at A0's own warmup rate on order 1,
against B_K, its flat-peak twin (`design-C8pwarm.md`). Descriptive; no rule. BKO's records come from
(o′)'s producer `c8pop._record` unchanged (they carry `c8pop`'s code hash, as B_K's do).

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    O="$METS_DATA/trackC/c8p/2026-12-08-warm"
    python -m trackC_writeup.c8pwarm ka --out "$O"        # GPU: B_K at 288 re-made, must equal (o′)'s
    python -m trackC_writeup.c8pwarm records --out "$O"   # GPU: BKO at 288, 304, 320, 352
    python -m trackC_writeup.c8pwarm read --out "$O"      # CPU
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8pop as op

DATA = op.DATA
BKO_ROOT = Path("/run/media/system/HDD_1TB/mets_data/c4pdf/BKO")
OP_OUT = DATA / "trackC/c8p/2026-12-06-op"          # (o′): B_K's records and reading
OP_SHA = "71ff858f0daf"
STATES = (288, 304, 320, 352)                       # offsets +32, +48, +64, +96 from 256
KA_STATE = 288
TAUS = ("9.61e-05", "0.0001", "0.0003")
ARM = "BKO"


class C8pwarmRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pwarm.py").read_bytes()).hexdigest()[:12]


def bko_ok(root: Path = BKO_ROOT) -> dict:
    """BKO: A0's 256 with B_K's moments, at lr_pythia, logged to 384, the four states saved."""
    meta = json.loads((root / "meta.json").read_text())
    mbk = json.loads((op.BK_ROOT / "meta.json").read_text())
    if meta.get("rate") != "lr_pythia" or list(meta.get("init", [])[:2]) != ["A0", 256] \
            or meta.get("init") != mbk.get("init"):
        raise C8pwarmRefused(f"{root}: rate {meta.get('rate')!r}, init {meta.get('init')} (B_K's {mbk.get('init')})")
    steps = sorted(r["step"] for r in op._log(root) if "step" in r)
    if steps != list(range(257, 385)):
        raise C8pwarmRefused(f"{root}: the log covers {steps[:1]}..{steps[-1:]}, not 257–384")
    for s in STATES:
        f = root / "ckpt" / f"step{s}" / "model.safetensors"
        if not f.is_file() or f.stat().st_size == 0:
            raise C8pwarmRefused(f"{root}: no populated checkpoint at {s}")
    return {"rate": meta["rate"], "init": meta["init"], "code": meta.get("code")}


def _setup_flags(torch) -> dict:
    return {"tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32)}


def ka(a) -> int:
    """B_K at 288 re-made on all 256 items by this command's path; equal to (o′)'s stored records or refuse."""
    from core.records import write_record
    from trackC_writeup import c8pm as cm
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    op.bk_ok()
    items = op._items()
    torch, device, tok, cr = cm._setup()
    ck = op.BK_ROOT / "ckpt" / f"step{KA_STATE}"
    model = cr.load_local(ck, device)
    n_states = model.config.num_hidden_layers + 1
    errs = []
    for it in items:
        mine = op._record(model, tok, device, it, "BK", KA_STATE, ck, n_states)
        f = op.rec_path(OP_OUT, "BK", KA_STATE, it.key)
        theirs = json.loads(f.read_text())
        op._check_rec(theirs, KA_STATE, it.sha256, f)
        err = float(np.max(np.abs(np.subtract(mine["e1c"], theirs["e1c"])) / np.abs(theirs["e1c"])))
        if mine["ids_sha"] != theirs["ids_sha"] or err != 0.0:
            raise C8pwarmRefused(f"known answer: BK {KA_STATE} {it.key}: ids {mine['ids_sha']} vs "
                                 f"{theirs['ids_sha']}, e1c rel err {err:.3e} (0.0 required)")
        errs.append(err)
    rec = {"code": code_sha(), "producer": op.code_sha(), "deps": op.deps(), "state": KA_STATE,
           "n": len(errs), "max_rel_err": max(errs), "flags": _setup_flags(torch), "device": str(device)}
    write_record(out / "ka.json", rec, require=("n",),
                 allow_constant={"max_rel_err": "an exact reproduction gives 0"})
    print(json.dumps({"ka": "pass", **rec}))
    return 0


def _ka_ok(out: Path) -> dict:
    f = out / "ka.json"
    k0 = json.loads(f.read_text()) if f.exists() else {}
    if k0.get("code") != code_sha() or k0.get("producer") != op.code_sha() or k0.get("deps") != op.deps() \
            or k0.get("max_rel_err") != 0.0:
        raise C8pwarmRefused("no known answer under this code and producer: run `ka` first")
    return k0


def _check_rec(r: dict, s: int, item_sha: str, f: Path) -> None:
    if r.get("code") != op.code_sha() or r.get("deps") != op.deps() or r.get("arm") != ARM or r.get("step") != s \
            or Path(r.get("source", "")).resolve() != (BKO_ROOT / "ckpt" / f"step{s}").resolve() \
            or r.get("item_sha") != item_sha:
        raise C8pwarmRefused(f"{f}: made under other code or producers, from another checkpoint or item")


def records(a) -> int:
    from trackC_writeup import c8pm as cm
    out = Path(a.out).resolve()
    _ka_ok(out)
    bko_ok()
    items = op._items()
    torch, device, tok, cr = cm._setup()
    first = True
    for s in STATES:
        for it in items:
            f = op.rec_path(out, ARM, s, it.key)
            if f.exists():
                _check_rec(json.loads(f.read_text()), s, it.sha256, f)
        todo = [it for it in items if not op.rec_path(out, ARM, s, it.key).exists()]
        if not todo:
            continue
        ck = BKO_ROOT / "ckpt" / f"step{s}"
        model = cr.load_local(ck, device)
        n_states = model.config.num_hidden_layers + 1
        for it in todo:
            rec = op._record(model, tok, device, it, ARM, s, ck, n_states)
            op._write_raw(op.rec_path(out, ARM, s, it.key), rec)
            if first:
                print(f"first record populated: {ARM} {s} {it.key} n {rec['n']} e1c[0] {rec['e1c'][0]:.6f} "
                      f"len {len(rec['e1c'])}", flush=True)
                first = False
        del model
        torch.cuda.empty_cache()
    return 0


# ---------------------------------------------------------------- the read (descriptive)

def counts(out: Path, arm: str, root: Path, items, taus, checker) -> dict:
    """(items, len(STATES)) outside counts per τ, as `c8pop.bk_counts`."""
    from core.metrics import energy_violation_severity
    from trackC_writeup import c8pk_rules as pk
    C = {k: np.zeros((len(items), len(STATES)), int) for k in taus}
    for j, it in enumerate(items):
        for i, s in enumerate(STATES):
            f = op.rec_path(out, arm, s, it.key)
            r = json.loads(f.read_text())
            checker(r, s, it.sha256, f)
            for k in taus:
                vio = np.zeros((1, len(r["e1c"]) - 1), int)
                for layer in energy_violation_severity(list(r["e1c"]), rel_tol=float(k))["violation_layers"]:
                    vio[0, layer - 1] = 1
                C[k][j, i] = int(pk.outside_count(vio)[0])
    return C


def family(CO: Mapping[str, np.ndarray], CB: Mapping[str, np.ndarray], taus) -> dict:
    """Pure: per-offset means of BKO, B_K and BKO − B_K; S_warm per item and its sign-flip cell."""
    from trackC_writeup import c8po_rules as ro
    res = {}
    for k in taus:
        o, b = np.asarray(CO[k], float), np.asarray(CB[k], float)
        if o.shape != b.shape or o.shape[1] != len(STATES):
            raise C8pwarmRefused(f"counts of shape {o.shape} and {b.shape}")
        d = o - b
        res[k] = {"BKO_mean": o.mean(axis=0).tolist(), "BK_mean": b.mean(axis=0).tolist(),
                  "excess_mean": d.mean(axis=0).tolist(),
                  "per_offset": [ro.sign_cell(d[:, i]) for i in range(len(STATES))],
                  "S_warm": d.sum(axis=1).tolist(), "S_warm_cell": ro.sign_cell(d.sum(axis=1))}
    return res


def lr_curves() -> dict:
    """For the overview page's figure: each run's logged lr per update, from its training log."""
    from trackC_writeup import c8pm as cm
    roots = {"BK": op.BK_ROOT, "BKup": cm.CKPT["BKup"], "BKM": cm.CKPT["BKM"], "BKL": cm.CKPT["BKL"], "BKO": BKO_ROOT}
    out = {}
    for arm, root in roots.items():
        lg = sorted((r["step"], r["lr"]) for r in op._log(root) if "step" in r)
        out[arm] = {"root": str(root), "steps": [s for s, _ in lg], "lr": [x for _, x in lg]}
    return out


def read(a) -> int:
    from core import library
    from core.records import write_record
    from trackC_writeup import c8pn_rules as rn
    from trackC_writeup import c8po as co
    out = Path(a.out).resolve()
    k0 = _ka_ok(out)
    bko = bko_ok()
    pinned = co._pinned(str((OP_OUT / "reading.json").relative_to(DATA)), OP_SHA)
    items = library.load("val", rn.K, context="C8′ (warm) read")
    if library.library_hash("val", rn.K) != pinned["library_hash"]:
        raise C8pwarmRefused("the library's val prefix is not the one (o′) read")
    taus = list(TAUS)
    CO = counts(out, ARM, BKO_ROOT, items, taus, _check_rec)
    CB = counts(OP_OUT, "BK", op.BK_ROOT, items, taus, op._check_rec)
    bk_stored = pinned["beside"]["bk_per_state"]
    idx = [bk_stored["steps"].index(s) for s in STATES]
    bk_same = all(np.allclose(np.asarray(CB[k]).mean(axis=0), np.asarray(bk_stored["mean"][k])[idx]) for k in taus)
    fam = family(CO, CB, taus)
    body = {"design": "trackC_writeup/design-C8pwarm.md", "code": code_sha(), "producer": op.code_sha(),
            "deps": op.deps(), "op_reading": OP_SHA, "split": "val", "k": rn.K,
            "library_hash": pinned["library_hash"], "taus": taus, "states": list(STATES),
            "offsets": [s - 256 for s in STATES], "bko": {**bko, "root": str(BKO_ROOT)},
            "ka": {"state": k0["state"], "n": k0["n"], "max_rel_err": k0["max_rel_err"], "flags": k0["flags"],
                   "ka_json_sha": hashlib.sha256((out / "ka.json").read_bytes()).hexdigest()[:12]},
            "checks": {"bk_means_equal_op": bool(bk_same)}, "family": fam,
            "beside": {"op_excess_per_offset": {a: pinned["beside"]["excess_per_offset"][a] for a in ("BKup", "BKM", "BKL")},
                       "lr": lr_curves()},
            "rerun": [f"python -m trackC_writeup.c8pwarm {c} --out $METS_DATA/trackC/c8p/2026-12-08-warm"
                      for c in ("ka", "records", "read")]}   # three runs, in order (CodeRabbit on #474)
    write_record(out / "reading.json", body, require=(("family",),),
                 allow_constant={"ka": "an exact reproduction gives 0", "checks": "True when it passes"})
    t = TAUS[0]
    print(json.dumps({"bk_means_equal_op": bk_same, "BKO_mean": fam[t]["BKO_mean"], "BK_mean": fam[t]["BK_mean"],
                      "excess": fam[t]["excess_mean"], "S_warm": fam[t]["S_warm_cell"]}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8pwarm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ka", "records", "read"):
        sub.add_parser(name).add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"ka": ka, "records": records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
