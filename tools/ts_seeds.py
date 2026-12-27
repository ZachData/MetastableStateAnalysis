"""X16 Q11's reachable form (`MATH_TRAINING_SYMMETRY.md` §17; tier 1, description): invariants across seeds.

Weights only, CPU. Per head, §13's six invariants (symmetric fraction, real-eigenvalue share, stable rank; OV and
non-rotary QK cores), and after step 0 the same on the part training added, M_t − M_0.

    python -m tools.ts_seeds run pythia-70m pythia-160m pythia-410m   # data/ts/q11/<size>.json, resumes per (seed, step)
    python -m tools.ts_seeds gate                                     # the planted checks; refuses
    python -m tools.ts_seeds read                                     # data/ts/q11/reading.json; needs a passing gate

Does not show which heads do what: an invariant the init predicts is not a role the init predicts.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from tools import ts_invariants as ti

SEEDS = tuple(range(10))
STEPS = (0, 16, 128, 256, 512, 1000, 2000, 4000, 16000, 143000)
LABEL_STEPS = (512, 2000, 143000)
INVARIANTS = ("sym_ov", "real_ov", "sr_ov", "sym_qk", "real_qk", "sr_qk")
EFFECT_ON = ("sym_ov", "sr_ov", "sym_qk", "sr_qk")     # §17: the planted effect's invariants
SIZES = {"pythia-70m": 512, "pythia-160m": 768, "pythia-410m": 1024}
RHO_BAR, P_BAR, N_PERM = 0.2, 0.001, 10000
EFFECT_STEP, EFFECT_BAR = 16, 0.8
Z_BAND = 3.0
AGREE = 9                                             # seeds of 10 for a label in (A)
KNOWN_TOL = 1e-9                                      # placed (§17 planted checks): §13.1 records
SD_ZERO = 1e-12
HUBS = ("/run/media/system/WDS_500/Mets/data/hf/hub", "/run/media/system/HDD_1TB/mets_data/hf/hub",
        "/run/media/system/WDS_500/Mets_hdd_storage/hf/hub")


class SeedsError(RuntimeError):
    pass


def out_dir() -> Path:
    return Path(os.environ.get("METS_DATA", str(Path(__file__).resolve().parents[1] / "data"))) / "ts" / "q11"


def run_sha() -> str:
    """What a record depends on: §13's per-head code and this file's loader, per-head numbers and run. A change to the
    gate or the reader does not stale a record; the reading names the file that made it (``code_sha``)."""
    src = "".join(inspect.getsource(x) for x in (repo_name, Weights, core_invariants, cores, head_invariants,
                                                 layers_of, shape_of, run))
    return hashlib.sha256(Path(ti.__file__).read_bytes() + src.encode()).hexdigest()[:12]


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def repo_name(size: str, seed: int) -> str:
    return f"models--EleutherAI--{size}" + (f"-seed{seed}" if seed else "")


class Weights:
    """One released checkpoint's tensors as float64 numpy, from the first hub that holds its weight file."""

    def __init__(self, size: str, seed: int, step: int, hubs: Sequence[str] = HUBS):
        for hub in hubs:
            repo = Path(hub) / repo_name(size, seed)
            ref = repo / "refs" / f"step{step}"
            if not ref.exists():
                continue
            self.rev = ref.read_text().strip()
            snap = repo / "snapshots" / self.rev
            st, pt = snap / "model.safetensors", snap / "pytorch_model.bin"
            if st.exists():
                from safetensors import safe_open
                f = safe_open(str(st), "np")
                self._get, self.file = f.get_tensor, str(st)
                return
            if pt.exists():
                import torch
                sd = torch.load(str(pt), map_location="cpu", weights_only=True)
                self._get, self.file = lambda k, sd=sd: sd[k].float().numpy(), str(pt)
                return
        raise SeedsError(f"no weight file for {size} seed {seed} step {step}")

    def __getitem__(self, k: str) -> np.ndarray:
        return np.asarray(self._get(k), dtype=np.float64)


# ---------------------------------------------------------------- per head (pure)

def core_invariants(A: np.ndarray, B: np.ndarray) -> Dict[str, float]:
    """The three invariants of M = A B (A n × k, B k × n)."""
    return {"sym": ti.sym_fraction(A, B), "real": ti.real_share(A, B),
            "sr": ti.stable_rank(ti.singular_values(A, B))}


def cores(f: Dict) -> Dict[str, tuple]:
    r = ti.ROT
    return {"ov": (f["O"], f["Vg"]), "qk": (f["Q"][r:].T, f["K"][r:])}


def head_invariants(f: Dict, f0: Optional[Dict]) -> Dict[str, float]:
    """``f0``: the same head at step 0, for the part training added (None at step 0 itself)."""
    out, now = {}, cores(f)
    for kind, (A, B) in now.items():
        for name, v in core_invariants(A, B).items():
            out[f"{name}_{kind}"] = v
        if f0 is not None:
            A0, B0 = cores(f0)[kind]
            dA, dB = np.hstack([A, -A0]), np.vstack([B, B0])          # M_t − M_0 as one factored core
            for name, v in core_invariants(dA, dB).items():
                out[f"d{name}_{kind}"] = v
    return out


# ---------------------------------------------------------------- the run

def layers_of(w: Weights, l: int):
    key = lambda n: f"gpt_neox.layers.{l}.{n}"                                                  # noqa: E731
    return (w[key("attention.query_key_value.weight")], w[key("attention.query_key_value.bias")],
            w[key("attention.dense.weight")], w[key("input_layernorm.weight")])


def shape_of(d: int):
    return {512: (6, 8), 768: (12, 12), 1024: (24, 16)}[d]


def run(size: str, out: Path) -> None:
    from core.records import write_record
    d = SIZES[size]
    L, nh = shape_of(d)
    path = out / f"{size}.json"
    rec = json.loads(path.read_text()) if path.exists() else {
        "size": size, "code": run_sha(), "d": d, "layers": L, "heads": nh, "cells": {}}
    if rec["code"] != run_sha():
        raise SeedsError(f"{path} was written by code {rec['code']}; move it aside")
    rec.pop("_populated", None)                            # the writer's own counts; it refuses to be handed them back
    for seed in SEEDS:
        if all(f"{seed}.{t}" in rec["cells"] for t in STEPS):
            continue
        w0 = Weights(size, seed, 0)
        if w0["gpt_neox.embed_in.weight"].shape[1] != d:
            raise SeedsError(f"{w0.file}: width is not {d}")
        first = rec["cells"].get(f"{seed}.0")
        if first is not None and first["rev"] != w0.rev:       # every later cell's added part subtracts this init
            raise SeedsError(f"{size} seed {seed}: the init is revision {w0.rev}; the record's is {first['rev']}")
        init = [layers_of(w0, l) for l in range(L)]
        heads0 = [[ti.head_factors(*init[l], nh, h) for h in range(nh)] for l in range(L)]
        for t in STEPS:
            if f"{seed}.{t}" in rec["cells"]:
                continue
            w = w0 if t == 0 else Weights(size, seed, t)
            rows = []
            for l in range(L):
                now = init[l] if t == 0 else layers_of(w, l)
                for h in range(nh):
                    rows.append(head_invariants(ti.head_factors(*now, nh, h), None if t == 0 else heads0[l][h]))
            rec["cells"][f"{seed}.{t}"] = {"rev": w.rev, "heads": {k: [r[k] for r in rows] for k in rows[0]}}
            write_record(path, rec, require=["cells"])
            med = {k: float(np.median(rec["cells"][f"{seed}.{t}"]["heads"][k])) for k in ("sym_ov", "sym_qk", "sr_ov")}
            print(f"{size} seed {seed} step {t:>6}: sym ov {med['sym_ov']:.4f} qk {med['sym_qk']:.4f} "
                  f"sr ov {med['sr_ov']:.1f}", flush=True)


# ---------------------------------------------------------------- the reading (pure over the records)

def cube(rec: Dict, step: int, key: str) -> np.ndarray:
    """(seeds, layers, heads) of one invariant at one step; refuses a record with a missing cell."""
    L, nh = rec["layers"], rec["heads"]
    missing = [f"{s}.{step}" for s in SEEDS if f"{s}.{step}" not in rec["cells"]]
    if missing:
        raise SeedsError(f"{rec['size']}: no record for {missing[0]}; `run` resumes")
    x = np.array([rec["cells"][f"{s}.{step}"]["heads"][key] for s in SEEDS], float)
    if not np.isfinite(x).all():
        raise SeedsError(f"{rec['size']} step {step} {key}: not finite")
    return x.reshape(len(SEEDS), L, nh)


def unit_ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks along the last axis, centred and scaled to unit length, so a dot product is Spearman's ρ.
    A constant row has no rank correlation and becomes zeros."""
    from scipy.stats import rankdata
    r = rankdata(x, axis=-1) - (x.shape[-1] + 1) / 2
    n = np.linalg.norm(r, axis=-1, keepdims=True)
    return np.divide(r, n, out=np.zeros_like(r), where=n > 0)


def mean_rho(x0: np.ndarray, xt: np.ndarray) -> float:
    """Spearman over heads within (seed, layer), averaged."""
    return float(np.mean(np.sum(unit_ranks(x0) * unit_ranks(xt), axis=-1)))


def perm_p(x0: np.ndarray, xt: np.ndarray, n: int = N_PERM, seed: int = 0) -> float:
    """Two-sided p of ``mean_rho`` with step-0 values permuted within (seed, layer)."""
    a, b = unit_ranks(x0).reshape(-1, x0.shape[-1]), unit_ranks(xt).reshape(-1, xt.shape[-1])
    obs = abs(float(np.mean(np.sum(a * b, axis=1))))
    rng, hits, rows = np.random.default_rng(seed), 0, np.arange(a.shape[0])[:, None]
    for _ in range(n):
        order = np.argsort(rng.random(a.shape), axis=1)
        hits += abs(float(np.mean(np.sum(a[rows, order] * b, axis=1)))) >= obs
    return (1 + hits) / (n + 1)


def first_step(z_by_step: Sequence) -> Optional[int]:
    """The first step whose median |z| passes the band (series in step order)."""
    return ti.first_over(z_by_step, Z_BAND)


def order_label(pairs: Sequence) -> Dict:
    """(t_OV, t_QK) per seed, None = never, which counts as after every step."""
    inf = 10 ** 9
    a = [(inf if o is None else o, inf if q is None else q) for o, q in pairs]
    n = {"ov_first": sum(o < q for o, q in a), "same_step": sum(o == q for o, q in a),
         "qk_first": sum(o > q for o, q in a)}
    words = {"ov_first": "OV first", "same_step": "same step", "qk_first": "QK first"}
    hit = [words[k] for k, v in n.items() if v >= AGREE]
    return {**n, "label": hit[0] if hit else "depends on the seed"}


def read_order(rec: Dict) -> Dict:
    d = rec["d"]
    mean0, sd0 = 0.5 + 1 / (2 * d), 1 / (math.sqrt(2) * d)
    t_first = {}
    for kind in ("ov", "qk"):
        z = np.stack([np.median(np.abs(cube(rec, t, f"sym_{kind}") - mean0) / sd0, axis=(1, 2)) for t in STEPS], 1)
        t_first[kind] = [first_step(list(zip(STEPS, row))) for row in z]
    out = order_label(list(zip(t_first["ov"], t_first["qk"])))
    for kind in ("ov", "qk"):                             # "never" is a reading; None would be a missing value
        out[f"t_{kind}"] = ["never" if t is None else t for t in t_first[kind]]
    return out


def read_shift(rec: Dict) -> Dict:
    out = {}
    for k in INVARIANTS:
        m0 = np.median(cube(rec, 0, k), axis=(1, 2))
        out[k] = []
        for t in STEPS[1:]:
            m = np.median(cube(rec, t, k), axis=(1, 2))
            sd = float(np.std(m, ddof=1))
            shift = float(m.mean() - m0.mean())
            out[k].append({"step": t, "mean": float(m.mean()), "seed_sd": sd, "shift": shift,
                           # quantized shares give identical medians whose float sd is ~1e-17, not 0
                           "shift_over_sd": abs(shift) / sd if sd > SD_ZERO else "seed sd 0"})
    return out


def read_picks(rec: Dict, n_perm: int = N_PERM) -> Dict:
    out = {}
    for k in INVARIANTS:
        x0 = cube(rec, 0, k)
        curve = {t: mean_rho(x0, cube(rec, t, k)) for t in STEPS[1:]}
        row = {"rho_by_step": curve, "rho_added_by_step": {t: mean_rho(x0, cube(rec, t, f"d{k}")) for t in STEPS[1:]},
               "at": {}}
        for t in LABEL_STEPS:
            p = perm_p(x0, cube(rec, t, k), n=n_perm)
            row["at"][t] = {"rho": curve[t], "p": p, "label": "the init picks" if picked(curve[t], p) else "not seen"}
        out[k] = row
    return out


def picked(rho: float, p: float) -> bool:
    return abs(rho) >= RHO_BAR and p < P_BAR


def gate_size(rec: Dict, known: Optional[Dict], n_perm: int = N_PERM) -> Dict:
    """§17's planted checks for one size. ``known``: §13.1's record for seed 0, where there is one."""
    out: Dict = {}
    out["effect"] = {k: mean_rho(cube(rec, 0, k), cube(rec, EFFECT_STEP, k)) for k in EFFECT_ON}
    # the label rule itself on seed s's init against seed s + 1's trained head: nothing may be picked
    null = {}
    for k in INVARIANTS:
        x0 = cube(rec, 0, k)
        for t in LABEL_STEPS:
            other = np.roll(cube(rec, t, k), -1, axis=0)
            null[f"{k}.{t}"] = (mean_rho(x0, other), perm_p(x0, other, n=n_perm))
    out["null_max_rho"] = max(abs(r) for r, _ in null.values())
    out["null_picked"] = sorted(c for c, (r, p) in null.items() if picked(r, p))
    if known is not None:
        worst = 0.0
        for t in STEPS:
            if str(t) not in known["steps"]:
                raise SeedsError(f"{rec['size']}: §13's record has no step {t}")
            for k in ("sym_ov", "sym_qk", "sr_ov", "sr_qk"):
                a = np.asarray(rec["cells"][f"0.{t}"]["heads"][k], float)
                b = np.asarray(known["steps"][str(t)]["heads"][k], float)
                worst = max(worst, float(np.max(np.abs(a - b))))
        out["known_max_diff"] = worst
    out["pass"] = bool(min(out["effect"].values()) >= EFFECT_BAR and not out["null_picked"]
                       and out.get("known_max_diff", 0.0) <= KNOWN_TOL)
    return out


KNOWN_SIZES = ("pythia-70m", "pythia-410m")          # §13 ran these; 160m has no record to compare with


def known_record(x16: Path, size: str) -> Optional[Dict]:
    """§13.1's record for seed 0: required where §13 ran, so a missing file cannot pass the check by absence."""
    p = x16 / f"{size}.json"
    if p.exists():
        return json.loads(p.read_text())
    if size in KNOWN_SIZES:
        raise SeedsError(f"{p}: the known-answer record is missing")
    return None


def records(out: Path) -> Dict[str, Dict]:
    recs = {}
    for size in SIZES:
        path = out / f"{size}.json"
        if not path.exists():
            raise SeedsError(f"{path}: run it first")
        recs[size] = json.loads(path.read_text())
        if recs[size]["code"] != run_sha():
            raise SeedsError(f"{path} was written by code {recs[size]['code']}")
    return recs


def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def known_shas(x16: Path) -> Dict:
    """§13.1's records by digest (None where there is none), so a gate is not read against references since changed."""
    return {s: file_sha(x16 / f"{s}.json") if (x16 / f"{s}.json").exists() else None for s in SIZES}


def gate(out: Path) -> Dict:
    from core.records import write_record
    res = {"code": code_sha(), "sizes": {}, "inputs": {}, "known": known_shas(out.parent / "x16")}
    for size, rec in records(out).items():
        known = known_record(out.parent / "x16", size)
        res["inputs"][size] = file_sha(out / f"{size}.json")
        res["sizes"][size] = gate_size(rec, known)
    res["pass"] = all(g["pass"] for g in res["sizes"].values())
    write_record(out / "gate.json", res, require=["sizes"])
    return res


def read(out: Path) -> Dict:
    from core.records import write_record
    recs = records(out)
    gp = out / "gate.json"
    if not gp.exists():
        raise SeedsError("no gate record: `gate` first")
    g = json.loads(gp.read_text())
    if not g["pass"] or g["code"] != code_sha():
        raise SeedsError(f"gate: pass {g['pass']}, code {g['code']}")
    if g["inputs"] != {s: file_sha(out / f"{s}.json") for s in recs}:
        raise SeedsError("the records changed since the gate")
    if g.get("known") != known_shas(out.parent / "x16"):
        raise SeedsError("§13.1's records changed since the gate: `gate` again")
    res = {"code": code_sha(), "inputs": g["inputs"], "sizes": {
        size: {"order": read_order(rec), "shift": read_shift(rec), "picks": read_picks(rec)}
        for size, rec in recs.items()}}
    write_record(out / "reading.json", res, require=["sizes"])
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("run", "gate", "read"))
    ap.add_argument("sizes", nargs="*", default=list(SIZES))
    a = ap.parse_args(argv)
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "run":
        for size in a.sizes:
            run(size, out)
        return 0
    if a.cmd == "gate":
        g = gate(out)
        print(json.dumps(g["sizes"], indent=1), "\npass", g["pass"])
        return 0 if g["pass"] else 1
    res = read(out)
    for size, r in res["sizes"].items():
        o = r["order"]
        print(f"{size}: {o['label']} (OV first {o['ov_first']}, same {o['same_step']}, QK first {o['qk_first']})")
        for k, row in r["picks"].items():
            at = "  ".join(f"{t}: ρ {v['rho']:+.3f} p {v['p']:.4f} {v['label']}" for t, v in row["at"].items())
            print(f"  {k:8s} {at}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
