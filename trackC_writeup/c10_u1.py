"""C10 U1: the heads' operator turn on every checkpointed run (`design-C10.md`; Blocked 230, the user's).

Tier 1, descriptive, weights only, CPU. Per head and checkpoint E2, the attractive energy fraction of
the head's OV core (C9 U2a's producer, `c9_u2.attractive_fraction` on `c9_u2.head_cores`, unchanged);
per run m(s) the median over heads, z(s) the exactly-0 share, d = 0.5 − min m, s* the first minimum,
readable when the head-bootstrap 95 % interval of m(s*) lies wholly below m(0)'s.

    METS_DATA=<main>/data python -m trackC_writeup.c10_u1 e2 --run pythia-70m     # one run, resumable
    METS_DATA=<main>/data python -m trackC_writeup.c10_u1 e2 --all
    METS_DATA=<main>/data python -m trackC_writeup.c10_u1 known                    # refuses on a miss
    METS_DATA=<main>/data python -m trackC_writeup.c10_u1 read                     # the table, the leans
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.records import write_record

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("METS_DATA", REPO / "data"))
OUT = DATA / "trackC" / "c10" / "2026-12-10-u1"
C9W = DATA / "trackC" / "c9" / "2026-11-26-u2a" / "weights"
HDD = Path("/run/media/system/HDD_1TB/mets_data")
HUB_HDD = HDD / "hf" / "hub"
HUB_MAIN = Path("/run/media/system/WDS_500/Mets/data/hf/hub")
HUB_STORE = Path("/run/media/system/WDS_500/Mets_hdd_storage/hf/hub")

SEED = 20261210
N_BOOT = 5000
POLY = (0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000, 54000, 143000)
C4_GRID = (0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512, 640, 768,
           1000, 1250, 1500, 2000, 3000, 3500, 4000)
D_GRID = tuple(range(0, 128, 4)) + tuple(range(128, 656, 16)) + tuple(range(656, 1000, 32)) + (1000,)


class C10Refused(RuntimeError):
    pass


def _released(size: str) -> List[Tuple[str, dict]]:
    out = []
    for k in range(10):
        name = f"pythia-{size}" + ("" if k == 0 else f"-seed{k}")
        hub = {("410m", 0): HUB_MAIN, ("160m", 0): HUB_HDD}.get((size, k),
              HUB_STORE if size == "160m" else HUB_HDD)
        out.append((name, {"family": f"{size} released", "kind": "hf", "hub": hub, "grid": POLY}))
    return out


RUNS: Dict[str, dict] = dict(
    _released("70m")
    + [("pythia-70m-warmup01", {"family": "70m long ramp", "kind": "hf", "hub": HUB_HDD, "grid": POLY})]
    + [(r, {"family": "70m harness", "kind": "local", "root": HDD / root / sub, "grid": C4_GRID})
       for r, root, sub in (("A0", "c4", "A0"), ("F", "c4", "F"), ("A0p", "c4pc", "A0p"), ("Fp", "c4pc", "Fp"))]
    + [(r, {"family": "70m flat, part peak", "kind": "local", "root": HDD / "c4pdf" / r, "grid": D_GRID})
       for r in ("Fh", "Ft")]
    + _released("160m") + _released("410m"))
RUN_INDEX = {r: i for i, r in enumerate(RUNS)}
SEVENTY = [r for r, c in RUNS.items() if c["family"].startswith("70m")]
SEEDS70 = [r for r, c in RUNS.items() if c["family"] == "70m released"]
SEEDS410 = [r for r, c in RUNS.items() if c["family"] == "410m released"]


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c10_u1.py", "trackC_writeup/c9_u2.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


# The E2 producer's own identity: the source of what writes an E2 record (CodeRabbit on #478: code_sha
# covers the reader too, so a reader-only edit made `e2 --all` refuse its own records). Names, not lines.
PRODUCER_DEFS = ("POLY", "C4_GRID", "D_GRID", "_released", "RUNS", "snapshot", "path_of", "head_e2")   # what sets the numbers; produce() only files them


def producer_sha_of(src_c10: str, src_c9: str) -> str:
    """sha256[:12] of the producer's top-level definitions in c10_u1.py's text, and c9_u2.py whole."""
    import ast
    tree = ast.parse(src_c10)
    seg = {}
    for node in tree.body:
        names = [node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else \
            [t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)] + \
            ([node.target.id] if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) else [])
        for n in names:
            if n in PRODUCER_DEFS:
                seg[n] = ast.get_source_segment(src_c10, node)
    if set(seg) != set(PRODUCER_DEFS):
        raise C10Refused(f"producer definitions missing: {sorted(set(PRODUCER_DEFS) - set(seg))}")
    h = hashlib.sha256()
    for n in PRODUCER_DEFS:
        h.update(seg[n].encode())
    h.update(src_c9.encode())
    return h.hexdigest()[:12]


def producer_sha() -> str:
    return producer_sha_of((REPO / "trackC_writeup/c10_u1.py").read_text(),
                           (REPO / "trackC_writeup/c9_u2.py").read_text())


# E2 records written under the whole-file code_sha, with the producer hash of that commit's text
# (92aef01, recomputed from `git show` by tests/test_trackC_c10_u1.py): accepted only while it equals
# producer_sha(), i.e. while the producer is unchanged since they were written.
LEGACY_CODES = {"893b86238b7f": "ad5aa4762f1d"}


def record_code_ok(code: str) -> bool:
    return code == producer_sha() or LEGACY_CODES.get(code) == producer_sha()


def snapshot(hub: Path, name: str, step: int) -> Path:
    d = hub / f"models--EleutherAI--{name}"
    ref = d / "refs" / f"step{step}"
    if not ref.is_file():
        raise C10Refused(f"{name}: no ref step{step} under {hub}")
    p = d / "snapshots" / ref.read_text().strip()
    if not (p / "config.json").is_file():
        raise C10Refused(f"{name} step {step}: snapshot {p} has no config.json")
    return p


def path_of(run: str, step: int) -> Path:
    c = RUNS[run]
    if c["kind"] == "hf":
        return snapshot(c["hub"], run, step)
    return c["root"] / "ckpt" / f"step{step}"


def head_e2(model) -> List[List[float]]:
    from trackC_writeup.c9_u2 import attractive_fraction, head_cores, layers_of
    layers, arch = layers_of(model)
    n_heads = model.config.num_attention_heads
    return [[attractive_fraction(c) for c in head_cores(l, arch, n_heads)] for l in layers]


def produce(run: str, out: Path = OUT, steps: Optional[Sequence[int]] = None) -> None:
    from trackC_writeup.c4_read import load_local
    d = out / "e2" / run
    d.mkdir(parents=True, exist_ok=True)
    code = producer_sha()
    for s in steps or RUNS[run]["grid"]:
        f = d / f"step{s}.json"
        if f.exists():
            if not record_code_ok(json.loads(f.read_text()).get("code")):
                raise C10Refused(f"refusing to resume: {f} was written by other code")
            continue
        t0 = time.time()
        p = path_of(run, s)
        m = load_local(p, "cpu")
        e2 = head_e2(m)
        del m
        write_record(f, {"run": run, "step": s, "code": code, "src": str(p), "e2": e2}, require=(("e2",),), indent=None)
        print(json.dumps({"run": run, "step": s, "m": round(float(np.median(e2)), 4),
                          "s": round(time.time() - t0, 1)}), flush=True)


def load_e2(run: str, out: Path = OUT) -> np.ndarray:
    """(heads, steps) on the run's grid; refuses a missing step or mixed code."""
    recs = []
    for s in RUNS[run]["grid"]:
        f = out / "e2" / run / f"step{s}.json"
        if not f.exists():
            raise C10Refused(f"{run}: no E2 record {f}")
        recs.append(json.loads(f.read_text()))
    if len({r["code"] for r in recs}) != 1:
        raise C10Refused(f"{run}: E2 records from more than one code")
    return np.array([np.ravel(r["e2"]) for r in recs]).T


# ---------------------------------------------------------------- the reader

def boot_median_ci(x: np.ndarray, rng, n: int = N_BOOT) -> Tuple[float, float]:
    idx = rng.integers(0, len(x), size=(n, len(x)))
    meds = np.median(x[idx], axis=1)
    return float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def read_run(E: np.ndarray, grid: Sequence[int], seed) -> dict:
    """E (heads, steps). d, s*, readable, z; the frozen statistic and the design's date rule."""
    if E.shape[1] != len(grid) or grid[0] != 0:
        raise C10Refused(f"E2 has {E.shape[1]} steps, grid {len(grid)} from {grid[0]}")
    m = np.median(E, axis=0)
    z = np.mean(E == 0.0, axis=0)
    i = int(np.argmin(m))                       # np.argmin returns the first minimum on a tie
    rng = np.random.default_rng(seed)
    ci0 = boot_median_ci(E[:, 0], rng)
    cis = boot_median_ci(E[:, i], rng)
    return {"d": float(0.5 - m[i]), "s_star": int(grid[i]), "readable": bool(cis[1] < ci0[0]),
            "m_min": float(m[i]), "m_min_ci": cis, "m0": float(m[0]), "m0_ci": ci0,
            "z_at_s_star": float(z[i]), "z_max": float(z.max()), "z_max_step": int(grid[int(np.argmax(z))]),
            "n_heads": int(E.shape[0]), "m": [float(v) for v in m], "z": [float(v) for v in z],
            "grid": [int(g) for g in grid]}


def leans(rows: Dict[str, dict]) -> dict:
    over = [r for r in SEVENTY if rows[r]["d"] >= 0.3]
    under = [r for r in SEEDS410 if rows[r]["d"] <= 0.4]
    L1 = {"label": "holds" if not over else "fails", "runs_at_or_over_0.3": over, "n": len(SEVENTY)}
    L2 = {"label": "holds" if not under else "fails", "seeds_at_or_under_0.4": under, "n": len(SEEDS410)}
    need = SEEDS70 + ["pythia-70m-warmup01", "A0", "F", "A0p", "Fp"]
    unread = [r for r in need if not rows[r]["readable"]]
    s = {r: rows[r]["s_star"] for r in need}
    i_ok = all(s["pythia-70m-warmup01"] > s[r] for r in SEEDS70)
    ii_ok = s["F"] < s["A0"] and s["Fp"] < s["A0p"]
    if unread:
        lab = "unread"
    elif i_ok and ii_ok:
        lab = "holds"
    else:
        lab = "fails: " + ", ".join(n for n, ok in (("(i)", i_ok), ("(ii)", ii_ok)) if not ok)
    L3 = {"label": lab, "unreadable": unread, "s_star": s, "i_warmup01_later_than_every_seed": i_ok,
          "ii_flat_earlier_than_harness": ii_ok}
    return {"L1": L1, "L2": L2, "L3": L3}


def read(out: Path = OUT) -> dict:
    code = code_sha()
    rows = {r: read_run(load_e2(r, out), RUNS[r]["grid"], [SEED, RUN_INDEX[r]]) for r in RUNS}
    e2_codes = sorted({json.loads(f.read_text())["code"] for f in (out / "e2").glob("*/step*.json")})
    for r, c in RUNS.items():
        rows[r]["family"] = c["family"]
    res = {"design": "trackC_writeup/design-C10.md", "code": code, "e2_codes": e2_codes, "seed": SEED, "n_boot": N_BOOT,
           "leans": leans(rows), "rows": rows}
    write_record(out / "read.json", res, require=(("rows",), ("leans",)))
    return res


# ---------------------------------------------------------------- known answers

def planted(grid: Sequence[int], rng, n_heads: int = 48, at: Optional[int] = None) -> np.ndarray:
    E = np.clip(rng.normal(0.5, 0.1, size=(n_heads, len(grid))), 0.0, 1.0)
    if at is not None:
        E[:, at] = np.clip(rng.normal(0.1, 0.02, size=n_heads), 0.0, 1.0)
    return E


def known_planted(seed: int = SEED) -> dict:
    rng = np.random.default_rng([seed, 999])
    bad = []
    for g in (POLY, C4_GRID, D_GRID):
        r = read_run(planted(g, rng), g, [seed, 0])
        if r["readable"] or r["d"] > 0.1:
            bad.append(("null", len(g), r["d"], r["readable"]))
        for k in range(1, len(g)):
            r = read_run(planted(g, rng, at=k), g, [seed, k])
            if not (r["readable"] and r["s_star"] == g[k] and abs(r["d"] - 0.4) < 0.05):
                bad.append(("effect", len(g), g[k], r["d"], r["s_star"], r["readable"]))
        E = planted(g, rng)
        E[:, 2] = E[:, len(g) - 1] = 0.0
        if read_run(E, g, [seed, 1])["s_star"] != g[2]:
            bad.append(("tie", len(g)))
    return {"pass": not bad, "failures": bad}


def known(out: Path = OUT) -> dict:
    res = {"planted": known_planted()}
    prod = {}
    # the steps C9 U2a stored (C4's 28-step GRID has no 3500; Pythia's 18): a missing one refuses
    expect = {"A0": tuple(x for x in C4_GRID if x != 3500), "A0p": tuple(x for x in C4_GRID if x != 3500),
              "pythia-410m": POLY}
    for run, c9 in (("A0", "A0"), ("A0p", "A0p"), ("pythia-410m", "410m")):
        worst, n = 0.0, 0
        for s in expect[run]:
            f9 = C9W / c9 / f"step{s}.json"
            if not f9.exists():
                raise C10Refused(f"known answer 1: C9's {f9} is missing")
            a = np.ravel(json.loads(f9.read_text())["e2"])
            b = np.ravel(json.loads((out / "e2" / run / f"step{s}.json").read_text())["e2"])
            if a.shape != b.shape:
                raise C10Refused(f"{run} step {s}: {b.shape} heads, C9 {a.shape}")
            worst, n = max(worst, float(np.max(np.abs(a - b)))), n + 1
        prod[run] = {"steps_compared": n, "max_abs_diff": worst, "pass": n == len(expect[run]) and worst <= 1e-12}
    res["producer"] = prod
    E = load_e2("pythia-410m", out)
    g = list(RUNS["pythia-410m"]["grid"])
    m = {s: float(np.median(E[:, g.index(s)])) for s in (128, 256, 512, 1000)}
    z1000 = float(np.mean(E[:, g.index(1000)] == 0.0))
    # PROJECT.md §3.12 A's three-decimal row (amended after the first run: the ROADMAP's two-digit
    # "0.39" is a double rounding, 0.3846 → 0.385 → 0.39; rounded once it is 0.38; design-C10.md, known answer 3)
    quoted = {128: 0.481, 256: 0.385, 512: 0.094, 1000: 0.0}
    res["quoted_410m"] = {"m": m, "z1000": z1000, "quoted": {str(k): v for k, v in quoted.items()},
                          "pass": all(abs(m[s] - q) <= 0.0005 for s, q in quoted.items()) and round(z1000, 2) == 0.62}
    res["pass"] = res["planted"]["pass"] and all(p["pass"] for p in prod.values()) and res["quoted_410m"]["pass"]
    write_record(out / "known.json", res, require=(("producer",), ("planted",)))
    if not res["pass"]:
        raise C10Refused(f"known answers: {json.dumps(res)[:1500]}")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("e2")
    p.add_argument("--run", choices=list(RUNS))
    p.add_argument("--all", action="store_true")
    sub.add_parser("known")
    sub.add_parser("read")
    a = ap.parse_args(argv)
    if a.cmd == "e2":
        for r in (list(RUNS) if a.all else [a.run]):
            produce(r)
    elif a.cmd == "known":
        print(json.dumps(known(), indent=1)[:3000])
    else:
        res = read()
        print(json.dumps(res["leans"], indent=1))
        for r, row in res["rows"].items():
            print(f"{r:22s} {row['family']:20s} d={row['d']:.3f} s*={row['s_star']:>6} "
                  f"readable={row['readable']!s:5} z(s*)={row['z_at_s_star']:.2f} zmax={row['z_max']:.2f}@{row['z_max_step']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
