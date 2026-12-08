"""C8′ (s2⁗) (`design-C8ps3.md` "(s2⁗)"): ν₋'s probe-to-probe spread at 256, 288 and 304.

Reads (s2″)'s `slq.jsonl` (seed 0) and the extra probes in `slq_probes.jsonl` (seeds 1–3, run by
`c8ps3s.py slq --seeds 1 2 3`), recomputes ν₋ at each cut from the stored tridiagonals with
`c8ps3.slq_stats`, and writes `probes_reading.json`: per state and seed ν₋ and λ_bottom; per pair and
cut whether the arm's ν₋ is below the twin's in all four probes, above in all four, or mixed;
and the check that a state's four λ_top agree within 3 %.
Descriptive: no rule label beyond that sign count, fixed before any of the new probes is read.

    python -m trackC_writeup.c8ps2q read --slq <dir with slq.jsonl and slq_probes.jsonl> --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Mapping, Optional, Sequence

from trackC_writeup import c8ps3 as s3

SEEDS = (0, 1, 2, 3)
STATES = (("T", 256), ("T", 272), ("E", 272), ("T", 288), ("E", 288), ("T", 304), ("L", 304))
PAIRS = ((("T", 272), ("E", 272)), (("T", 288), ("E", 288)), (("T", 304), ("L", 304)))
CUTS = ("abs0.05", "abs0.1", "rel0.01")          # |θ| > 0.05, > 0.1, > 1 % of λ_top (as (s2‴))
BELOW, ABOVE, MIXED = "arm below in all four", "arm above in all four", "mixed"


class C8ps2qRefused(RuntimeError):
    pass


def nu_at(alpha: Sequence[float], beta: Sequence[float], cut: str) -> tuple[float, float, float]:
    """(ν₋, λ_top, λ_bottom) at one cut, from one probe's tridiagonal."""
    top = s3.slq_stats(alpha, beta)["top"]
    kind, v = cut[:3], float(cut[3:])
    st = s3.slq_stats(alpha, beta, v / top if kind == "abs" else v)
    return st["nu_neg"], st["top"], st["bottom"]


def sign_count(twin: Sequence[float], arm: Sequence[float]) -> str:
    if len(twin) != len(SEEDS) or len(arm) != len(SEEDS):
        raise C8ps2qRefused(f"need {len(SEEDS)} probes on each side, got {len(twin)}, {len(arm)}")
    if all(a < t for a, t in zip(arm, twin)):
        return BELOW
    if all(a > t for a, t in zip(arm, twin)):
        return ABOVE
    return MIXED


def load(slq_dir: Path) -> dict:
    """{(run, step, seed): row}; seed 0 from slq.jsonl, the rest from slq_probes.jsonl; refuses gaps and
    duplicates."""
    rows: dict = {}
    for name in ("slq.jsonl", "slq_probes.jsonl"):
        for line in (slq_dir / name).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["run"], r["step"], r.get("seed", s3.SEED))
            if k in rows:
                raise C8ps2qRefused(f"duplicate probe {k}")
            rows[k] = r
    missing = [(r, s, sd) for r, s in STATES for sd in SEEDS if (r, s, sd) not in rows]
    if missing:
        raise C8ps2qRefused(f"missing probes: {missing}")
    return rows


def read_body(rows: Mapping) -> dict:
    states = {}
    for r, s in STATES:
        per = {}
        for sd in SEEDS:
            x = rows[(r, s, sd)]
            per[str(sd)] = {c: nu_at(x["alpha"], x["beta"], c)[0] for c in CUTS}
            per[str(sd)]["bottom"] = x["bottom"]
            per[str(sd)]["top"] = x["top"]
            per[str(sd)]["N_neg_plus_N_pos"] = x["N_neg"] + x["N_pos"]
        states[f"{r}{s}"] = per
    pairs = {}
    for (tr, ts), (ar, as_) in PAIRS:
        tw, ar_ = states[f"{tr}{ts}"], states[f"{ar}{as_}"]
        pairs[f"{ar}{as_}/{tr}{ts}"] = {c: sign_count([tw[str(sd)][c] for sd in SEEDS],
                                                       [ar_[str(sd)][c] for sd in SEEDS]) for c in CUTS}
    spread = {k: {c: max(v[str(sd)][c] for sd in SEEDS) - min(v[str(sd)][c] for sd in SEEDS) for c in CUTS}
              for k, v in states.items()}
    tops = {k: [v[str(sd)]["top"] for sd in SEEDS] for k, v in states.items()}
    checks = {f"top_within_3pct_{k}": max(t) <= 1.03 * min(t) for k, t in tops.items()}
    return {"pass": all(checks.values()), "checks": checks, "states": states, "pairs": pairs, "spread": spread}


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def main(argv: Optional[Sequence[str]] = None) -> int:
    from core.records import write_record
    ap = argparse.ArgumentParser(prog="c8ps2q")
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("read")
    q.add_argument("--slq", required=True)
    q.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = Path(a.slq)
    rows = load(d)
    body = read_body(rows)
    inputs = {n: hashlib.sha256((d / n).read_bytes()).hexdigest()[:12] for n in ("slq.jsonl", "slq_probes.jsonl")}
    batches = {r["batch_sha256"] for r in rows.values()}
    if len(batches) != 1:
        raise C8ps2qRefused(f"probes on different batches: {batches}")
    rec = {"design": "trackC_writeup/design-C8ps3.md (s2⁗)", "code": code_sha(), "c8ps3": s3.code_sha(),
           "inputs": inputs, "batch_sha256": batches.pop(), "seeds": list(SEEDS), "cuts": list(CUTS), **body}
    # "pairs" holds strings, which `populated` does not count: require the numbers they are made from
    # (the first version required "pairs" and was refused after the probes ran; LESSONS 2)
    write_record(Path(a.out) / "probes_reading.json", rec, require=["states", "spread"],
                 allow_constant={"spread": "four probes agreeing exactly (e.g. no negative mass beyond a cut) is a valid zero spread"})
    print(json.dumps({"pairs": body["pairs"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
