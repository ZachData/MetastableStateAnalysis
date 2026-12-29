"""
Audit of the findings page's row "the mean's falls are spread over coordinates up to step 2,000 and concentrate
between 2,000 and 4,000" (C5 unit 2's parked falls), rebuilt from the released weights. Its own forward (HF), its
own mean of the unit token states, its own count of the fewest coordinates holding half of a fall and its own
random rotations (so the rotation fraction need not be equal; the counts and medians should be). Shared with the
producer: the definitions (design-C5.md), the weights and the prompt texts. Tier 1; scores nothing.

    python -m trackC_writeup.audit1228_c5late
"""
import json
from pathlib import Path

import numpy as np

from core.config import PROMPTS
from core.record_load import fingerprint, load_record
from core.records import write_record
from trackC_writeup.audit1228_a5 import MAX_TOKENS, NAMES, e1

REPO = Path(__file__).resolve().parent.parent
HUB = Path("/run/media/system/HDD_1TB/mets_data/hf/hub")
THEIRS = REPO / "data" / "trackC" / "c5" / "2026-12-27-u2b" / "reading.json"
OUT = REPO / "data" / "trackC" / "audit1228"
SEEDS, STEPS, ROTATIONS = range(1, 10), (2000, 4000, 8000), 100


def states(seed: int, step: int, ids: dict) -> dict:
    """{prompt: (m by layer (25, d), E_1 by layer)}; m the mean of the unit token states."""
    import torch
    from transformers import GPTNeoXForCausalLM
    model = GPTNeoXForCausalLM.from_pretrained(
        f"EleutherAI/pythia-410m-seed{seed}", revision=f"step{step}", cache_dir=str(HUB),
        local_files_only=True, torch_dtype=torch.float32).eval()
    out = {}
    with torch.no_grad():
        for name, x in ids.items():
            hs = model.gpt_neox(torch.tensor([x]), output_hidden_states=True, use_cache=False).hidden_states
            X = [h[0].numpy().astype(np.float64) for h in hs]
            m = np.stack([(x_ / np.linalg.norm(x_, axis=1, keepdims=True)).mean(0) for x_ in X])
            out[name] = (m, [e1(h[0].numpy()) for h in hs])
    return out


def falls_of(st: dict) -> tuple:
    """(before, after) means of the counted falls of E_1 at which the mean's squared norm falls."""
    A, B = [], []
    for m, e in st.values():
        e = np.asarray(e)
        for t in np.flatnonzero((e[:-1] - e[1:]) / np.abs(e[:-1]) > 1e-3):
            if (m[t + 1] ** 2).sum() - (m[t] ** 2).sum() < -1e-12:
                A.append(m[t]), B.append(m[t + 1])
    return np.array(A), np.array(B)


def half(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Per fall, how many coordinates, the largest losses first, make up half the change of ||m||^2."""
    d = np.sort(B ** 2 - A ** 2, axis=1)
    return (np.cumsum(d, axis=1) > 0.5 * d.sum(1, keepdims=True)).sum(1) + 1


def main() -> None:
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", revision="step143000")
    ids = {n: tok(PROMPTS[n], truncation=True, max_length=MAX_TOKENS)["input_ids"] for n in NAMES}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "c5late.json"
    code = fingerprint(__file__)
    old = load_record(path, expect={"code": code})
    rec = {"code": code, "cells": {}} if old is None else old
    rec.pop("_populated", None)
    theirs = json.loads(THEIRS.read_text())["per_seed"]
    for seed in SEEDS:
        if str(seed) in rec["cells"]:
            continue
        rng = np.random.default_rng([1228, seed])
        rots = []
        for _ in range(ROTATIONS):
            q, r = np.linalg.qr(rng.standard_normal((1024, 1024)))
            rots.append(q * np.sign(np.diag(r)))
        row = {}
        for step in STEPS:
            A, B = falls_of(states(seed, step, ids))
            k = half(A, B)
            frac_rot = np.mean([half(A @ q.T, B @ q.T) <= k for q in rots], axis=0)
            share = float(np.mean(frac_rot <= 0.05))
            was = theirs[str(seed)][str(step)]
            row[str(step)] = {"n": int(len(k)), "median_k": float(np.median(k)), "share": share,
                              "aligned": bool(share >= 0.5), "their_n": was["n"],
                              "their_median_k": was["median_k_half"], "their_share": was["frac_f_rot_le"]}
            print(seed, step, row[str(step)], flush=True)
        rec["cells"][str(seed)] = row
        write_record(path, rec, require=("cells",), allow_constant={"cells": "a first record holds one seed"})
    cells = rec["cells"].values()
    rec["summary"] = {str(t): {"aligned_seeds": int(sum(c[str(t)]["aligned"] for c in cells)),
                               "falls": int(sum(c[str(t)]["n"] for c in cells)),
                               "their_falls": int(sum(c[str(t)]["their_n"] for c in cells)),
                               "median_share": float(np.median([c[str(t)]["share"] for c in cells])),
                               "median_k_equal": int(sum(c[str(t)]["median_k"] == c[str(t)]["their_median_k"]
                                                         for c in cells))} for t in STEPS}
    write_record(path, rec, require=("cells", "summary"))
    print(json.dumps(rec["summary"]))


if __name__ == "__main__":
    main()
