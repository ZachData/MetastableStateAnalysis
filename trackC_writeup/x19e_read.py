"""
X19e's reader (`design-X19e.md`): the OV-turn predictions P-OV1-P-OV3 scored on the five CRFM GPT-2 small seeds'
weights records from C9 U2a (`data/trackC/c9/2026-11-26-u2a/weights/<seed>/step<s>.json`, each head's attractive
share by layer). Written and pushed before those records are opened. **It refuses to read unless the registry holds
at least one active P-OV entry whose `instrument` names this file's fingerprint** (`core.record_load.fingerprint`
over this file; printed by `python -m trackC_writeup.x19e_read sha`), so a reader edited after registration does not
score; it scores only the active entries (not withdrawn, dormant or superseded). P-OV4 (induction) needs forward
passes and a producer of its own; it is not read here.

    python -m trackC_writeup.x19e_read read [--records <dir>]

Rules, as `design-X19e.md` states them, per seed on the median over the 144 heads at each tag:
- P-OV1: the step-0 median in [0.4, 0.6] and the least median over tags 10-16000 at most 0.25; holds on >= 4 of 5.
- P-OV2: at that least tag, at least 9 of the 12 layers' medians at most 0.25; holds on >= 4 of 5.
- P-OV3: the median at 16000 exceeds the least by >= 0.1; holds on >= 4 of 5. A seed whose least is at 16000
  (still falling at the window's end) does not hold: that is h0, "the turn lasts" (`/challenge-pr` on #498; the
  first draft refused the entry there).
A refusal (a missing record, records of two codes, a seed or grid other than the design's) scores nothing.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from core.record_load import fingerprint
from core.records import write_record

REPO = Path(__file__).resolve().parent.parent
RECORDS = REPO / "data" / "trackC" / "c9" / "2026-11-26-u2a" / "weights"
REGISTRY = REPO / "claims" / "registry.json"
OUT = REPO / "data" / "trackC" / "x19e"
SEEDS = ("alias", "battlestar", "caprica", "darkmatter", "expanse")
GRID = (0, 10, 20, 40, 60, 80, 100, 150, 200, 250, 350, 400, 450, 500, 550, 600, 700, 800, 900, 1000,
        1100, 1200, 1400, 1600, 1800, 2000, 2400, 2800, 3200, 3600, 4000, 6000, 8000, 12000, 16000)
LAYERS, HEADS = 12, 12
TURNED, START, LAYERS_NEEDED, RECOVERY, SEEDS_NEEDED = 0.25, (0.4, 0.6), 9, 0.1, 4
#: the inclusive bars (<= 0.25, >= 0.1) are compared with this slack, so a value on the bar up to rounding counts
EPS = 1e-9
IDS = ("P-OV1", "P-OV2", "P-OV3")


class X19eRefused(RuntimeError):
    pass


def code_sha() -> str:
    return fingerprint(Path(__file__))


def registered(registry: Path | None = None, sha: str | None = None) -> list:
    """The active P-OV ids in the registry; refuses one whose `instrument` does not name this reader's fingerprint."""
    preds = json.loads((registry or REGISTRY).read_text())["predictions"]
    sha = sha or code_sha()
    out = []
    for p in preds:
        if p["id"] not in IDS or p.get("status") != "active" or p.get("superseded_by"):
            continue
        if sha not in str(p.get("instrument", "")):
            raise X19eRefused(f"{p['id']}: its instrument does not name this reader's fingerprint {sha}")
        out.append(p["id"])
    return [i for i in IDS if i in out]


def load(records: Path) -> dict:
    """seed -> (tags, layers, heads) shares; refuses a missing record, a wrong shape or two codes."""
    out, codes = {}, set()
    for seed in SEEDS:
        arr = []
        for s in GRID:
            f = records / seed / f"step{s}.json"
            if not f.exists():
                raise X19eRefused(f"no record {f}")
            r = json.loads(f.read_text())
            codes.add(r["code"])
            if r["step"] != s or r["run"] != seed:
                raise X19eRefused(f"{f}: names run {r['run']} step {r['step']}")
            e = np.asarray(r["e2"], dtype=float)
            if e.shape != (LAYERS, HEADS):
                raise X19eRefused(f"{f}: e2 shape {e.shape}")
            arr.append(e)
        out[seed] = np.stack(arr)
    if len(codes) != 1:
        raise X19eRefused(f"records from {len(codes)} codes")
    return out


def per_seed(e: np.ndarray) -> dict:
    """The three rules' cells for one seed's (tags, layers, heads) shares."""
    med = np.median(e.reshape(len(GRID), -1), axis=1)
    later = range(1, len(GRID))
    k = min(later, key=lambda i: med[i])
    layers_turned = int((np.median(e[k], axis=1) <= TURNED + EPS).sum())
    return {"start": float(med[0]), "least": float(med[k]), "least_at": GRID[k], "end": float(med[-1]),
            "layers_turned": layers_turned,
            "P-OV1": bool(START[0] - EPS <= med[0] <= START[1] + EPS and med[k] <= TURNED + EPS),
            "P-OV2": layers_turned >= LAYERS_NEEDED,
            "still_falling": k == len(GRID) - 1,
            "P-OV3": bool(k < len(GRID) - 1 and med[-1] - med[k] >= RECOVERY - EPS)}


NEEDS = {"P-OV1": ("start", "least", "least_at"), "P-OV2": ("least_at", "layers_turned"),
         "P-OV3": ("least", "least_at", "end", "still_falling")}


def score(shares: dict, ids) -> dict:
    """Only the registered entries' cells, and only the numbers they need, are kept (CodeRabbit on #498): an
    unregistered entry's result is not computed into the output."""
    keep = {k for i in ids for k in (i, *NEEDS[i])}
    cells = {s: {k: v for k, v in per_seed(e).items() if k in keep} for s, e in shares.items()}
    out = {"seeds": cells}
    for i in ids:
        n = int(sum(c[i] for c in cells.values()))
        out[i] = {"label": "holds" if n >= SEEDS_NEEDED else "does not hold", "seeds_holding": n}
    return out


def read(records: Path, registry: Path | None = None) -> None:
    ids = registered(registry)
    if not ids:
        raise X19eRefused("no active P-OV entry in claims/registry.json: register before reading (design-X19e.md)")
    res = score(load(records), ids)
    write_record(OUT / "reading.json", {**res, "registered": ids, "records": str(records), "code": code_sha()},
                 require=("seeds",))
    for i in ids:
        print(i, res[i])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["read", "sha"])
    ap.add_argument("--records", type=Path, default=RECORDS)
    a = ap.parse_args()
    if a.cmd == "sha":
        print(code_sha())
    else:
        read(a.records)


if __name__ == "__main__":
    main()
