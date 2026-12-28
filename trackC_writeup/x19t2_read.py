"""
X19t' unit 1's T1 and unit 2, read after `x19t2 read` refused (design-X19t2.md, amendment 2): a failed ablation
positive control refuses T1 on that arm and nothing else. The words are `x19t2`'s own functions; T2 is
`x19t2_t2`'s.

    python -m trackC_writeup.x19t2_read
"""
import json

import numpy as np

from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup import x19t, x19t2

OUT = x19t2.OUT


def get(arm: str, seed: int, name: str) -> dict:
    r = json.loads((OUT / f"{arm}_s{seed}" / f"{name}.json").read_text())
    if r["code"] != x19t2.code_sha():
        raise x19t.Refused(f"{arm}_s{seed}/{name} is of another code")
    return r


def main() -> int:
    unit1 = {}
    for arm in x19t2.ABLATED:
        gate = [float(np.median(get(arm, s, "record")["e2"][-1])) <= x19t2.REPULSIVE for s in x19t2.SEEDS]
        recs = [get(arm, s, "ablate") for s, ok in zip(x19t2.SEEDS, gate) if ok]
        failed = [r["seed"] for r in recs if not r["planted"]["pass"]]
        unit1[arm] = {
            "gate": gate, "planted_failed_seeds": failed,
            "T1": "refused: the ablation's positive control failed" if failed else x19t2.t1_word(recs),
            "per_seed": [{"seed": r["seed"], "n_R": len(r["R"]), "R": r["R_delta"]["all"],
                          "random_median": float(np.median([d["all"] for d in r["random_deltas"]])),
                          "random_max": max(d["all"] for d in r["random_deltas"]),
                          "each_R_max": max(d["all"] for d in r["each_R"]),
                          "every_head": r["planted"]["every"], "intact": r["intact_loss"]} for r in recs]}
    old = json.loads((x19t.OUT / "arms" / "bulk.json").read_text())["arms"]
    ladder = {"IID": [old["IID"][f"s{s}"]["e2_rest"][-1] for s in x19t2.SEEDS]}
    for arm in x19t2.MIXES:
        ladder[arm] = [get(arm, s, "record")["bulk"]["e2_rest"][-1] for s in x19t2.SEEDS]
    ladder["SHUF"] = [old["SHUF"][f"s{s}"]["e2_rest"][-1] for s in x19t2.SEEDS]
    vals = [float(np.median(v)) for v in ladder.values()]
    mix = {arm: {"e2": [float(np.median(get(arm, s, "record")["e2"][-1])) for s in x19t2.SEEDS],
                 "top_share": [get(arm, s, "record")["bulk"]["top_share"][-1] for s in x19t2.SEEDS]}
           for arm in x19t2.MIXES}
    out = {"unit1": unit1, "unit2": {"e2_rest": ladder, "medians": vals, "word": x19t2.bag_word(vals), "mix": mix},
           "code": fingerprint(__file__, x19t2.__file__)}
    write_record(OUT / "reading_amended.json", out, require=("unit1", "unit2"),
                 allow_constant={"unit1": "words and counts may repeat"})
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
