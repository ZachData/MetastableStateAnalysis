"""
Audit, continued (2026-12-29): C10 U4's edited arms at steps 4000 and 143000, G rebuilt by the 12-28 audit's own
forward, flip and mirror (audit1228_u4). **Arms only.** The recorded "specific" cells at these steps were read
against mostly damage-matched controls (1 of 9 flip cells size-matched at 4000, 0 of 12 at 143000), which that code
does not make, so no control is drawn and no specific / not-specific label is checked. U3's all-heads flip is built
in another frame and is not rebuilt either.

Read rule, fixed before any output: an arm's G "reproduces" if within 1e-3 of the record's.

    python -m trackC_writeup.audit1229_u4 4000 143000
"""
import json
import sys
import time

from core.record_load import fingerprint, load_record
from core.records import write_record
from trackC_writeup import audit1228_u4 as a

OUT = a.REPO / "data" / "trackC" / "audit1229"
TOL = 1e-3


def one_step(step: int) -> None:
    import torch
    a.STEP = step
    model = a.load()
    fw, ids = a.Forward(model), a.probe()
    theirs = json.loads(a.THEIRS.read_text())["steps"][str(step)]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"u4_arms_{step}.json"
    code = fingerprint(__file__, a.__file__, a.THEIRS)
    old = load_record(path, expect={"code": code})
    rec = {"code": code, "cells": {}} if old is None else old
    rec.pop("_populated", None)
    with torch.no_grad():
        xs = fw.states(ids)
        base = a.gain(fw.logits(xs[0], 0), ids)
        lib = a.gain(model(ids, output_attentions=False).logits, ids)
        rec["known"] = {"base_G": base, "library_G": lib, "their_base_G": theirs["base_G"]}
        print(step, rec["known"], flush=True)
        if abs(base - lib) > TOL or abs(base - theirs["base_G"]) > TOL:
            raise RuntimeError("the forward is not the model's, or the record is of another probe")
        for l in range(len(model.gpt_neox.layers)):
            parts = [a.head_parts(fw, l, h) for h in range(fw.H)]
            for kind, key in (("flip", "t"), ("mirror", "m")):
                name = f"{kind}_L{l}"
                if name in rec["cells"]:
                    continue
                t0 = time.time()
                edit = {h: a.edit_of(U, a.turned(T, kind) - T) for h, (U, T) in enumerate(parts)}
                G = a.gain(fw.logits(xs[l], l, edit), ids)
                was = theirs["cells"][f"{key}_L{l}"]["G"]["value"]
                rec["cells"][name] = {"G": G, "their_G": was, "gap": abs(G - was)}
                write_record(path, rec, require=("cells",), allow_constant={"cells": "a first record holds one cell"})
                print(step, name, round(G, 4), round(was, 4), f"gap {abs(G - was):.1e} {time.time() - t0:.0f}s",
                      flush=True)
    gaps = [c["gap"] for c in rec["cells"].values()]
    rec["summary"] = {"cells": len(gaps), "reproduced": int(sum(g <= TOL for g in gaps)), "max_gap": max(gaps)}
    write_record(path, rec, require=("cells", "summary"))
    print(step, json.dumps(rec["summary"]), flush=True)


if __name__ == "__main__":
    import torch
    torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    for s in sys.argv[1:3]:
        one_step(int(s))
