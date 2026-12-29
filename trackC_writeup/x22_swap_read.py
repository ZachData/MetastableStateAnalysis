"""
X22 unit B1's read (design-X22b.md). `x22_swap read` crashed on its own write: it required numbers of two fields
that hold words. Editing that file would refuse the three seeds' records (its bytes are in their code hash), so
the write is here; the word rules are `x22_swap`'s own, called unchanged.

    python -m trackC_writeup.x22_swap_read
"""
import json

from core.records import write_record
from trackC_writeup import x22_swap as sw


def main() -> None:
    recs = {s: json.loads((sw.OUT / f"seed{s}.json").read_text()) for s in sw.SEEDS}
    if any(r["code"] != sw.code_sha() for r in recs.values()):
        raise RuntimeError("a record is of another code: re-run")
    if not all(r["k1_pass"] and r["k2_pass"] for r in recs.values()):
        raise RuntimeError("K1 or K2 failed: no reading")
    w4, w5, planted = {}, {}, {}
    for s, r in recs.items():
        v4 = r["base"]["step4"]["v"]
        planted[s] = bool(r["x4"]["plant4"]["v"] < v4 and r["x4"]["plant4_proj"]["v"] >= v4 - 1)
        w4[s] = sw.word_x4(v4, r["x4"]) if planted[s] else "refused: the planted effect failed"
        w5[s] = sw.word_x5(r["base"]["step0"]["v"], r["x5"])
    every = lambda key: {str(s): {k: v[key] for part in ("base", "x4", "x5") for k, v in r[part].items()}
                         for s, r in recs.items()}
    out = {"x4_words": {str(s): w4[s] for s in w4}, "x5_words": {str(s): w5[s] for s in w5},
           "x4_overall": sw.overall(w4), "x5_overall": sw.overall(w5),
           "planted": {str(s): planted[s] for s in planted}, "v": every("v"), "s": every("s"),
           "code": sw.code_sha()}
    write_record(sw.OUT / "reading.json", out, require=("v", "s"))
    print(json.dumps({k: v for k, v in out.items() if k != "s"}))


if __name__ == "__main__":
    main()
