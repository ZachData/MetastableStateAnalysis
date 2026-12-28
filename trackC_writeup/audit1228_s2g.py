"""
Audit of the paper's "copying survives the rotation's removal" (S2 R2, arm b): the copying gain G under the edit and
under 40 matched random edits, at the four scored steps. Edits and controls from `audit1228_s2ctl` (this audit's own,
new draws), the probe and G from `audit1228_u4`. Shared with the record: the definitions, the released weights and
the probe's seed. Tier 1; scores nothing.

    python -m trackC_writeup.audit1228_s2g
"""
import json
import time
from pathlib import Path

import numpy as np

from core.record_load import fingerprint, load_record
from core.records import write_record
from trackC_writeup.audit1228_s2ctl import HUB, N_CTL, STORED, Prompts, control, edit, frames
from trackC_writeup.audit1228_u4 import gain, probe

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "data" / "trackC" / "audit1228"
STEPS = (1000, 2000, 4000, 143000)


def main() -> None:
    import torch
    from transformers import GPTNeoXForCausalLM
    torch.set_num_threads(8)
    ids = probe()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "s2g.json"
    code = fingerprint(__file__, *(REPO / "trackC_writeup" / f"audit1228_{m}.py" for m in ("s2ctl", "u4", "a5")))
    old = load_record(path, expect={"code": code})
    rec = {"code": code, "cells": {}} if old is None else old
    rec.pop("_populated", None)
    for step in STEPS:
        if str(step) in rec["cells"]:
            continue
        t0 = time.time()
        model = GPTNeoXForCausalLM.from_pretrained("EleutherAI/pythia-410m", revision=f"step{step}",
                                                   cache_dir=str(HUB), local_files_only=True,
                                                   torch_dtype=torch.float32, attn_implementation="eager").eval()
        was = json.loads((STORED / f"arms_{step}.json").read_text())["configs"]
        drawn = json.loads((STORED / f"gates_{step}.json").read_text())["configs"]
        with torch.no_grad():
            fw = Prompts(model)
            fr = frames(fw)
            Qs = [[torch.from_numpy(Q.astype(np.float32)) for Q, _, _ in row] for row in fr]

            def G(Ds) -> float:
                edits = None if Ds is None else [
                    {h: (Qs[l][h], torch.from_numpy(np.ascontiguousarray(D, dtype=np.float32)))
                     for h, D in enumerate(row)} for l, row in enumerate(Ds)]
                return gain(model.embed_out(fw.states(ids, edits)[-1]), ids)

            base = G(None)
            if abs(base - was["base"]["G"]) > 1e-3:
                raise RuntimeError(f"step {step}: the unedited G is {base}, the record's {was['base']['G']}")
            per = [[edit("b", K, U) for _, K, U in row] for row in fr]
            arm = G([[D for D, _ in row] for row in per])
            rng = np.random.default_rng([1228, step, 2])
            ctl = [G([[control(fr[l][h][1], D, W, rng) for h, (D, W) in enumerate(row)]
                      for l, row in enumerate(per)]) for _ in range(N_CTL)]
        theirs = [drawn[f"ctl_b_{d}"]["G"] for d in range(N_CTL)]
        word = lambda v, c: "lower" if v < min(c) else "higher" if v > max(c) else "as its controls"      # noqa: E731
        rec["cells"][str(step)] = {"base": base, "G": arm, "their_G": was["b"]["G"],
                                   "range": [min(ctl), float(np.median(ctl)), max(ctl)],
                                   "their_range": [min(theirs), float(np.median(theirs)), max(theirs)],
                                   "label": word(arm, ctl), "their_label": word(was["b"]["G"], theirs)}
        write_record(path, rec, require=("cells",))
        print(step, "cell", rec["cells"][str(step)], f"{time.time() - t0:.0f}s", flush=True)
        del model, fw, fr, Qs


if __name__ == "__main__":
    main()
