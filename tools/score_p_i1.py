"""tools/score_p_i1.py — P-I1's p-value, for the first time with a real null.

Everything before this file supplied one piece: `tools/run/curve.py` the raw
relay series, `tools/run/behavioural.py` the real behavioural series,
`tools/run/relay_null.py` the relay-count null (PROJECT.md §3.4) on the
pre-filtered forming axis (§3.1), and `p7_motifs/formation_gate.py`'s
`skip_no_rise` the arm-side half of §3.1's fix. This is the first script that
calls `p_value_p_i1` with all four in place.

It does NOT adjudicate. `adjudicate_p_i1(..., adjudicate=True)` writes an
entry to `claims/adjudications/`, which stays empty on purpose until the
author decides this result should be registered there -- printing a number
is not that decision, and this script does not make it for them.

Usage
-----
    python3 -m tools.run.relay_null      # writes relay_null_series.json first
    python3 -m tools.score_p_i1          # writes claims/audits/p_i1_real_run.json
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("METS_REPO", str(Path(__file__).resolve().parents[1])))  # this checkout, not a hard-coded main tree
DATA = Path(os.environ.get("METS_DATA", str(REPO / "data")))
sys.path.insert(0, str(REPO))

from core.changepoint_colocation import REGISTERED_P_I1_SWEEP
from p7_motifs.formation_gate import P_I1_RELAY_OWNER, p_value_p_i1

STEPS = list(REGISTERED_P_I1_SWEEP)

RECORD_PATH = REPO / "claims" / "audits" / "p_i1_real_run.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return f"{path.name}:{h.hexdigest()[:16]}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-write", action="store_true",
                    help=f"do not write {RECORD_PATH.name}")
    args = ap.parse_args(argv)
    null_path = DATA / "analysis" / "relay_null_series.json"
    behav_path = DATA / "analysis" / "behavioural_series.json"
    if not null_path.exists():
        print(f"{null_path} is missing; run `python3 -m tools.run.relay_null` "
              f"first (~40 min over the real sweep).")
        return 1
    if not behav_path.exists():
        print(f"{behav_path} is missing; run "
              f"`python3 -m tools.run.behavioural --write` first.")
        return 1

    null = json.loads(null_path.read_text())
    behav = json.loads(behav_path.read_text())

    if [int(s) for s in null["steps"]] != STEPS:
        print(f"{null_path} is not on the registered sweep")
        return 1
    if null["relay_owner"] != P_I1_RELAY_OWNER:
        print(f"{null_path} was scored under relay_owner="
              f"{null['relay_owner']!r}, not the registered "
              f"{P_I1_RELAY_OWNER!r}")
        return 1

    forming_heads = null["forming_heads"]          # ["l,h", ...]
    excess = null["above_null_excess"]
    behav_series = behav["series_excl_repeated"]
    missing = [h for h in forming_heads if h not in behav_series]
    if missing:
        print(f"{len(missing)} forming heads have no behavioural series "
              f"(e.g. {missing[:3]}); the two artifacts do not agree on the "
              f"head axis")
        return 1

    relay_strength = [excess[h] for h in forming_heads]
    induction_score = [behav_series[h] for h in forming_heads]

    res = p_value_p_i1(STEPS, relay_strength, induction_score,
                       skip_no_rise=True)

    print(f"P-I1, relay_owner={P_I1_RELAY_OWNER!r}, "
          f"{null['n_replicates']} null replicates, "
          f"{len(forming_heads)} heads on the forming axis\n")
    print(f"p_value       = {res['p_value']}")
    print(f"p_reciprocal  = {res['p_reciprocal']}")
    print(f"verdict       = {res['verdict']}")
    print(f"reason        = {res['reason']}")
    if res.get("arms"):
        arm = res["arms"][0]
        print(f"n_units       = {arm['n_units']}  "
              f"(n_skipped_no_rise = {arm.get('n_skipped_no_rise')})")
        print(f"attainable_floor = {arm['attainable_floor']}")
        print(f"mean_distance_log_step = {arm['mean_distance_log_step']}")
    if res.get("endpoint_flags"):
        print(f"\nendpoint_flags (reported, no p-value): "
              f"{res['endpoint_flags']}")
    print(f"\nNOT adjudicated: claims/adjudications/ is untouched by this "
          f"script. adjudicate_p_i1(..., adjudicate=True) is the author's "
          f"call.")

    # The record. Until 2026-09-19 this script printed and returned, so the
    # only p-value this project had ever produced against real artifacts lived
    # in stdout and in PROJECT.md's prose, with its inputs under git-ignored
    # data/. That is the gap §3.36 named and score_claim_c.py's convention
    # closes: write the record whether or not the number is quotable.
    record = {
        "prediction": "P-I1",
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "relay_owner": P_I1_RELAY_OWNER,
        "n_replicates": null["n_replicates"],
        "seed": null.get("seed"),
        "steps": STEPS,
        "n_forming_heads": len(forming_heads),
        "inputs": [_sha256(null_path), _sha256(behav_path)],
        "result": res,
        "p_value_is_not_quotable": (
            "PROJECT.md §3.7: the p-value is K-dependent — 0.14143 at K = 50 "
            "and 0.89355 at K = 100, same verdict — because 36 heads share one "
            "coset of the relay axis. Both were counted with rounding-broken "
            "ties; at K = 100 the exact count is 0.9545 (§3.99), and since "
            "2026-12-04 the arm emits no p there, 1,910 of 2,001 pairings "
            "tying the observation (§3.100); K = 50 not re-run. What is "
            "robust and IS quotable: the "
            "verdict INSUFFICIENT at both K, the observed mean distance "
            "(~2.018 log-step, nowhere near alpha), n_units and the floor. "
            "Any citation of a single p for P-I1 is quoting the K, not the "
            "evidence."),
        "adjudicated": False,
    }
    if not args.no_write:
        RECORD_PATH.parent.mkdir(parents=True, exist_ok=True)
        RECORD_PATH.write_text(json.dumps(record, indent=2) + "\n")
        print(f"record: {RECORD_PATH.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
