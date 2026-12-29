"""
X22 B1, **post hoc** (written after seeds 3 and 8 were read; no words, not counted): X5's part A split into the
writers' rank-one changes with every bias ("write": attention out, MLP out) and the readers' ("read": QKV, MLP in,
embedding, with no bias), each added to step 0's weights alone. Then "write" in its two halves: "bias" (every bias
change) and "outmat" (the output matrices' rank-one changes).

    python -m trackC_writeup.x22_swap_beside
"""
import json

import numpy as np

from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup import x22_step0 as s0
from trackC_writeup import x22_swap as sw

WRITERS = (".att_out.w", ".mlp_out.w")


def split(w0: dict, w8: dict) -> dict:
    out = {"write": {}, "read": {}, "bias": {}, "outmat": {}}
    for name, a in w0.items():
        d = w8[name] - a
        add = dict.fromkeys(out)
        if sw.is_matrix(name):
            s, u, v = sw.top_one(d)
            one = (s * np.outer(u, v)).astype(np.float32)
            if name.endswith(WRITERS):
                add["write"] = add["outmat"] = one
            else:
                add["read"] = one
        elif name.endswith(".b"):
            add["write"] = add["bias"] = d
        for k in out:
            out[k][name] = a if add[k] is None else a + add[k]
    return out


def main() -> None:
    rows, vocab = s0.prompt_rows(s0.real_records())
    res = {}
    for seed in sw.SEEDS:
        w0, w8 = sw.load(seed, 0), sw.load(seed, 8)
        got = {k: sw.count(sw.e1s(sw.run_states(v, rows, vocab))) for k, v in split(w0, w8).items()}
        res[str(seed)] = {k: {"v": v["v"], "v5": v["v5"], "s": v["s"], "layers": v["layers"]} for k, v in got.items()}
        print(seed, {k: (v["v"], round(v["s"], 4)) for k, v in got.items()}, flush=True)
    write_record(sw.OUT / "beside_split.json", {"seeds": res, "code": fingerprint(__file__, sw.__file__)},
                 require=("seeds",), allow_constant={"seeds": "counts may be 0"})


if __name__ == "__main__":
    main()
