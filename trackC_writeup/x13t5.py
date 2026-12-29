"""
X13 (d)'s Parked item (design-X13t5.md): prompts violating at transition 5 in F, A0 and Ft4. Stored records, CPU.

    python -m trackC_writeup.x13t5
"""
import json
from pathlib import Path

from core.record_load import fingerprint
from core.records import write_record
from trackA_force.a1a import V1
from trackC_writeup import c4_close as cc
from trackC_writeup import c4pdf_rules as rl
from trackC_writeup import c8pd

C4 = c8pd.DATA / "trackC" / "c4" / "2026-11-12-u2"
OUT = c8pd.DATA / "trackC" / "x13t5"
STEPS = (1000, 1250, 1500, 2000, 3000, 3500, 4000)
FROM, T, BAR = 2000, 5, 4                       # the rule's states, the transition, a majority of 7


def word(counts: dict) -> str:
    """counts[arm][tau]: {step: prompts violating at T}, for F and A0."""
    late = {a: [v[s] >= BAR for v in counts[a].values() for s in STEPS if s >= FROM] for a in ("F", "A0")}
    if not any(late["F"]) and not any(late["A0"]):
        return "F-tenth's own"
    if all(sum(x) * 2 >= len(x) for x in late.values()):
        return "ordinary"
    return "mixed"


def main() -> None:
    arms = tuple(c8pd.gate()["gated_arms"])
    states = c8pd.joined_states(4000)
    mats = c8pd.mats(states, arms)
    ref = json.loads((c8pd.OUT / "reading_4000.json").read_text())["R1"]["per_tau"]
    for k in arms:
        got = c8pd.r1_label(rl.transient(mats[k], states), states, 4000)
        if got["later_runs"] != ref[k]["later_runs"]:
            raise RuntimeError(f"known answer: {k} later runs {got['later_runs']} against {ref[k]['later_runs']}")
    near = {s: min(states, key=lambda x: abs(x - s)) for s in STEPS}
    counts = {"Ft4": {k: {s: int(mats[k][states.index(near[s])][T]) for s in STEPS} for k in arms}}
    read = {}
    for a in ("F", "A0"):
        paths = {(s, p): C4 / a / "records" / f"step{s}_{p}.json" for s in STEPS for p in V1}
        recs = {k: json.loads(f.read_text()) for k, f in paths.items()}
        codes = {r["code"] for r in recs.values()}
        if len(codes) != 1:
            raise RuntimeError(f"{a}: records of more than one code: {sorted(codes)}")
        read[a] = {"code": codes.pop(), "sha": fingerprint(*[paths[k] for k in sorted(paths)])}
        counts[a] = {k: {s: int(cc.per_transition(recs, k, list(STEPS))[i][T]) for i, s in enumerate(STEPS)}
                     for k in arms}
    out = {"word": word(counts), "counts": counts, "ft4_states": near, "transition": T, "inputs": read,
           "code": fingerprint(__file__, Path(c8pd.__file__), Path(cc.__file__), Path(rl.__file__))}
    write_record(OUT / "reading.json", out, require=("counts",),
                 allow_constant={"counts": "counts may all be 0"})
    print(out["word"])
    for a, by in counts.items():
        for k, v in by.items():
            print(f"{a:4s} tau {k:9s}", " ".join(f"{s}:{n}" for s, n in v.items()))


if __name__ == "__main__":
    main()
