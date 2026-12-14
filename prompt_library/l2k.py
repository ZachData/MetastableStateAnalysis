"""
prompt_library/l2k.py — queue row X11b: which kinds of text carry the library's gap against the 7 v1 prompts
(`prompt_library/design-L.md` "X11b", frozen before any reading; from L′ (a)'s Parked). CPU only: it reads L′ (a)'s
records (`prompt_library/l2p.py`, n = full) and T5 U2's per-prompt records, and writes three descriptive tables:
the 7's percentiles in the library's item distribution, the gap by subset, and the nearest subset to each prompt.
No rule, no label. Tier 1, description.
    METS_DATA=<main>/data python -m prompt_library.l2k read --recs <l2p dir> --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from core import library
from prompt_library import l2, l2p
from trackA_force.a1a import DATA, V1
from trackT_timaeus import t5c

K1_TOL = 1e-12
K2_TOL = 1e-9
MID = slice(1, -1)


class L2kRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("prompt_library/l2k.py", "prompt_library/l2p.py", "prompt_library/l2.py", "trackT_timaeus/t5c.py"):   # t5c: BOOT_SEED, mid_series
        h.update((l2p.REPO / f).read_bytes())
    return h.hexdigest()[:12]


def item_mid(A: np.ndarray) -> np.ndarray:
    """Each item's ρ_mid: the median over the middle states of its ρ; ``A`` (items, states) → (items,)."""
    return np.median(np.asarray(A, np.float64)[:, MID], 1)


def percentile_of(value: float, pop: np.ndarray) -> float:
    """The share of ``pop`` strictly below ``value``, plus half the ties (mid-rank), in percent."""
    pop = np.asarray(pop)
    return float(100.0 * ((pop < value).sum() + 0.5 * (pop == value).sum()) / pop.size)


def series_of(A: np.ndarray) -> np.ndarray:
    """ρ_mid per step from (steps, items, states): the item mean, then the median over the middle states."""
    return t5c.mid_series(A)


def nearest(prompt_series: np.ndarray, sub_series: Dict[str, np.ndarray]) -> tuple:
    """The subset whose series is nearest (largest absolute difference over the steps) and every distance."""
    d = {k: float(np.max(np.abs(prompt_series - v))) for k, v in sub_series.items()}
    best = min(d, key=d.get)
    return best, d


def prompt_series(u2: Path, name: str, steps: Sequence[int]) -> np.ndarray:
    """(steps, prompts, states) per-prompt ρ of T5 U2's records."""
    return np.stack([np.asarray(json.loads((u2 / name / f"step{s}.json").read_text())["rho_per_prompt"], np.float64)
                     for s in steps])


def modal_votes(votes: Sequence[str]) -> tuple:
    """Every tied mode of ``votes``, in a fixed (sorted) order, and the top count."""
    top = max(votes.count(v) for v in votes)
    return sorted({v for v in votes if votes.count(v) == top}), top


def tables(recs: dict, name: str, subsets: np.ndarray, u2: Path, u2_series: Sequence[float], t_star_step: int,
           sub_min: int = l2.SUBSET_MIN) -> dict:
    steps = recs["steps"]
    i512 = recs["prefix_set"].index(l2p.MAX_TOKENS)
    A = recs["rho"][..., i512]                                           # (steps, items, states)
    ts = steps.index(t_star_step)
    PP = prompt_series(u2, name, steps)                                  # (steps, 7, states)
    s_L = series_of(A)
    s7 = series_of(PP.transpose(0, 1, 2))                                # the prompts play the items
    if float(np.max(np.abs(s7 - np.asarray(u2_series)))) > K2_TOL:
        raise L2kRefused(f"{name}: the 7's series rebuilt from per-prompt records differs from T5 U2's")
    big = sorted({x for x in subsets.tolist() if (subsets == x).sum() >= sub_min}, key=lambda x: -int((subsets == x).sum()))
    sub_series = {x: series_of(A[:, subsets == x]) for x in big}
    pooled = np.zeros_like(A[:, 0, :])
    for x in sorted(set(subsets.tolist())):
        pooled += A[:, subsets == x].sum(1)
    k1 = float(np.max(np.abs(series_of((pooled / A.shape[1])[:, None, :]) - s_L)))
    if k1 > K1_TOL:
        raise L2kRefused(f"{name}: the subsets pooled differ from the library's series by {k1}")
    items_t = item_mid(A[ts])
    prompts_t = np.median(PP[ts][:, MID], 1)                             # each prompt's ρ_mid at t*
    pct = [percentile_of(float(v), items_t) for v in prompts_t]
    gap = {}
    for x in big:
        sel = subsets == x
        Cs = l2p.boot_counts(int(sel.sum()), np.random.default_rng(t5c.BOOT_SEED))     # items resampled within the subset
        b = np.median(np.einsum("bn,ns->bs", Cs, A[ts][sel])[:, MID], -1)
        gap[x] = {"n": int(sel.sum()), "s_sub": float(sub_series[x][ts]), "gap": float(s7[ts] - sub_series[x][ts]),
                  "s_sub_p5_p95": [float(v) for v in np.percentile(b, [5, 95])]}
    near = {}
    for pi, p in enumerate(V1):
        ser = series_of(PP[:, pi:pi + 1, :])
        best, d = nearest(ser, sub_series)
        near[p] = {"nearest": best, "distance": d[best], "distances": d}
    return {"t_star_step": t_star_step, "s7": float(s7[ts]), "s_library": float(s_L[ts]),
            "percentile_of_each_prompt": dict(zip(V1, pct)), "n_above_library_median": int((prompts_t > np.median(items_t)).sum()),
            "library_item_mid_p10_p50_p90": [float(v) for v in np.percentile(items_t, [10, 50, 90])],
            "gap_by_subset": gap, "nearest_subset": near, "K1": k1}


def read(a) -> int:
    recs = l2p.collect(Path(a.recs), a.k)
    rd = json.loads((Path(a.recs) / "reading.json").read_text())
    if not rd.get("gate", {}).get("pass") or "reading" not in rd:
        raise L2kRefused("L′ (a)'s reading did not pass its gate; no table is read")
    u2d = Path(a.u2_dir)
    u2 = json.loads((u2d / "reading.json").read_text())["reading"]
    subsets = np.asarray([e[1] for e in library.manifest()["splits"][l2p.SPLIT]["items"][:a.k]])
    h256 = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]               # noqa: E731
    u2_files = sorted(u2d.glob("*/step*.json"))
    res = {"recs": str(a.recs), "library_hash": library.library_hash(l2p.SPLIT, a.k), "k": a.k,
           "code": code_sha(),
           "inputs": {"l2p_reading_sha256": h256(Path(a.recs) / "reading.json"),
                      "l2p_meta_sha256": h256(Path(a.recs) / "meta.json"),
                      "u2_dir": str(u2d), "u2_reading_sha256": h256(u2d / "reading.json"),
                      "u2_step_records": {"n": len(u2_files), "sha256_of_the_files_hashes": hashlib.sha256(
                          "".join(h256(f) for f in u2_files).encode()).hexdigest()[:12]}},
           "trajectories": {}}
    for name, r in recs.items():
        res["trajectories"][name] = tables(r, name, subsets, u2d, u2[name]["series"]["rho_mid"],
                                           rd["reading"][name]["q1"]["t_star_step"])
    stable = {}
    for p in V1:
        votes = [res["trajectories"][n]["nearest_subset"][p]["nearest"] for n in recs]
        modes, top = modal_votes(votes)
        stable[p] = {"modal_nearest": modes, "votes": votes, "same_on_at_least_5_of_6": top >= 5}
    res["nearest_stable"] = stable
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "reading.json").write_text(json.dumps(res, indent=1) + "\n")  # json-writer: descriptive tables, no numbers record
    for n, t in res["trajectories"].items():
        print(n, "t*", t["t_star_step"], "pct", {p: round(v) for p, v in t["percentile_of_each_prompt"].items()},
              "above median", t["n_above_library_median"])
    print(json.dumps({p: (v["modal_nearest"], v["same_on_at_least_5_of_6"]) for p, v in stable.items()}))
    print(json.dumps(res["inputs"]))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("read")
    sp.add_argument("--recs", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--u2-dir", default=str(DATA / l2.U2_DIR))
    sp.add_argument("--k", type=int, default=l2p.K)
    a = ap.parse_args(argv)
    return read(a)


if __name__ == "__main__":
    raise SystemExit(main())
