"""C5 unit 2's parked falls at 2000, 4000 and 8000 (`design-C5.md`, the 2026-12-27 section; tier 1, post hoc).

Unit 2's records and unit 2's rule (`c5_mean.family`, `f_rot`, the same rotations), on later steps. No forward pass.

    python -m trackC_writeup.c5_mean_late [--out DIR]
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from core.records import write_record
from trackC_writeup import c5_mean as cm

LATE_STEPS = (2000, 4000, 8000)
MIN_FALLS = 5
U2 = cm.DATA / "trackC" / "c5" / "2026-10-24-u2"
OUT = cm.DATA / "trackC" / "c5" / "2026-12-27-u2b"


def cell(fr: np.ndarray) -> Dict:
    """One seed's falls at one step (or pooled): unit 2's Q2 label, or unread under MIN_FALLS."""
    if len(fr) < MIN_FALLS:
        return {"n": int(len(fr)), "label": "unread"}              # no fraction: the writer refuses a None
    al = float(np.mean(fr <= cm.F_ROT))
    return {"n": int(len(fr)), "frac_f_rot_le": al, "median_f_rot": float(np.median(fr)), "label": cm.label_q2(al)}


def tally_read(labels: Dict[int, str]) -> Dict:
    """Unit 2's tally over the seeds that were read; no label if fewer than 7 were."""
    read = {s: v for s, v in labels.items() if v != "unread"}
    if len(read) < cm.KEPT:
        return {"of": len(read), "label": "no tally"}
    return cm.tally(read)


def seed_cells(ms, e1s, seed: int) -> Dict:
    fam = cm.family(ms, e1s, steps=LATE_STEPS)
    Qs = cm.rotations(cm.N_ROT, fam["A"].shape[1], cm.ROT_SEED + seed)
    fr, _ = cm.f_rot(fam["A"], fam["B"], Qs)
    k = cm.k_half(fam["A"], fam["B"])
    steps = np.array([s for s, _, _ in fam["keys"]])
    out = {str(s): {**cell(fr[steps == s]),
                    **({"median_k_half": float(np.median(k[steps == s]))} if (steps == s).any() else {})}
           for s in LATE_STEPS}
    out["pooled"] = cell(fr)
    out["skipped_small"], out["skipped_rise"] = fam["skipped_small"], fam["skipped_rise"]
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    per, codes = {}, set()
    for seed in cm.ALL_SEEDS:
        ms, e1s, cds = cm._load(U2, seed)
        codes |= cds
        per[seed] = seed_cells(ms, e1s, seed)
        print(seed, " | ".join(f"{s}: n {per[seed][str(s)]['n']} "
                               f"{per[seed][str(s)].get('frac_f_rot_le')} {per[seed][str(s)]['label']}" for s in LATE_STEPS),
              flush=True)
    if len(codes) != 1:
        raise cm.MeanRefused(f"records from more than one code version: {codes}")
    tallies = {k: tally_read({s: r[k]["label"] for s, r in per.items() if s != 0})
               for k in [str(s) for s in LATE_STEPS] + ["pooled"]}
    rec = {"code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12], "record_code": sorted(codes)[0],
           "tally": tallies, "per_seed": {str(s): r for s, r in per.items()}}
    write_record(a.out / "reading.json", rec, require=["per_seed"])
    print(tallies)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
