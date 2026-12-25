"""X19g″ beside (post hoc, `/challenge-pr` on #489 finding 2): does `L7H8` match on the token or on its context?

S2's probe repeats a sequence verbatim, so the earlier copy of a token (i − 96) also shares its whole preceding
context. Two inputs separate them:

* **shuffled probe**: each of S2's 16 sequences s followed by s[π] (π a seeded permutation); a destination's earlier
  copy now has a different predecessor. dup = mass on that copy; ctx = mass on the position after the predecessor's
  earlier copy (where a context-matcher looks);
* **v1 text**: per destination i, earlier same-id positions j ≥ 1 split by whether id_{j−1} equals id_{i−1}.

**Rule (written before this file's first output):** per step, "token" if the shuffled dup ≥ 0.5, "context" if the
shuffled dup < 0.2 and ctx > dup, else "mixed". Steps 2000, 4000, 8000, 143000; `L7H8` and `L7H0` (the next
strongest dup head). Description, beside X19g″'s frozen label, which does not move.

    METS_DATA=<main>/data python -m trackC_writeup.x19g2_dup     # GPU, seconds
"""
from __future__ import annotations

import hashlib
import json
import sys

import numpy as np

from core.records import write_record
from trackB_circuit.b2a import REPO
from trackC_writeup import x19g2 as g

STEPS = (2000, 4000, 8000, 143000)
HEADS = ("L7H8", "L7H0")
SEED = 19123
TOKEN_BAR, CONTEXT_BAR = 0.5, 0.2          # placed (docstring rule, before output)


def shuffled_probe(base: np.ndarray, seed: int = SEED):
    """(n, 2·rep) ids and, per sequence, the permutation used for its second half."""
    rng = np.random.default_rng(seed)
    rep = base.shape[1] // 2
    out, perms = [], []
    for row in base:
        s = row[:rep]
        p = rng.permutation(rep)
        out.append(np.concatenate([s, s[p]]))
        perms.append(p)
    return np.stack(out), np.stack(perms)


def shuffled_masses(A: np.ndarray, perm: np.ndarray):
    """Mean (dup, ctx) mass over destinations 96 + k, k ≥ 1, where the two targets differ."""
    rep = len(perm)
    d, c, n = 0.0, 0.0, 0
    for k in range(1, rep):
        i, dup, ctx = rep + k, perm[k], perm[k - 1] + 1
        if dup == ctx:
            continue
        d += float(A[i, dup])
        c += float(A[i, ctx])
        n += 1
    return d / n, c / n, n


def text_masses(A: np.ndarray, ids: np.ndarray):
    """Mean mass on earlier same-id positions with a different / the same predecessor, and the even-spread chance
    of the different-predecessor set, over destinations that have such positions."""
    diff, same, chance, nd, ns = 0.0, 0.0, 0.0, 0, 0
    for i in range(2, len(ids)):
        J = np.nonzero(ids[1:i] == ids[i])[0] + 1
        if len(J) == 0:
            continue
        dj = J[ids[J - 1] != ids[i - 1]]
        sj = J[ids[J - 1] == ids[i - 1]]
        if len(dj):
            diff += float(A[i, dj].sum())
            chance += float((1 - A[i, 0]) * len(dj) / i)
            nd += 1
        if len(sj):
            same += float(A[i, sj].sum())
            ns += 1
    return {"diff_pred": diff / max(nd, 1), "same_pred": same / max(ns, 1) if ns else None,
            "diff_chance": chance / max(nd, 1), "n_diff": nd, "n_same": ns}


def label(dup: float, ctx: float) -> str:
    if dup >= TOKEN_BAR:
        return "token"
    if dup < CONTEXT_BAR and ctx > dup:
        return "context"
    return "mixed"


def main() -> int:
    import torch
    from trackS_subspace import s2
    out = g.OUT / "beside_dup.json"
    base = s2.probe_ids()
    sp, perms = shuffled_probe(base)
    res = {"code": hashlib.sha256((REPO / "trackC_writeup/x19g2_dup.py").read_bytes()).hexdigest()[:12],
           "rule": {"token": TOKEN_BAR, "context": CONTEXT_BAR}, "seed": SEED, "steps": {}}
    for step in STEPS:
        model, tok = s2.load(step)
        inp = s2.Inputs(tok, "cuda")
        row = {}
        with torch.no_grad():
            o = model(torch.as_tensor(sp, device="cuda"), output_attentions=True)
            for n in HEADS:
                l, h = g.parse(n)
                ds, cs = [], []
                for q in range(sp.shape[0]):
                    d, c, _ = shuffled_masses(o.attentions[l][q, h].double().cpu().numpy(), perms[q])
                    ds.append(d)
                    cs.append(c)
                row[n] = {"shuffled_dup": float(np.mean(ds)), "shuffled_ctx": float(np.mean(cs))}
            del o
            tm = {n: [] for n in HEADS}
            for p, ids in inp.v1.items():
                o = model(ids, output_attentions=True)
                for n in HEADS:
                    l, h = g.parse(n)
                    tm[n].append(text_masses(o.attentions[l][0, h].double().cpu().numpy(), ids[0].cpu().numpy()))
                del o
        for n in HEADS:
            ms = tm[n]
            w = np.array([m["n_diff"] for m in ms], float)
            row[n]["text_diff_pred"] = float(np.average([m["diff_pred"] for m in ms], weights=w))
            row[n]["text_diff_chance"] = float(np.average([m["diff_chance"] for m in ms], weights=w))
            ws = np.array([m["n_same"] for m in ms], float)
            row[n]["text_same_pred"] = (float(np.average([m["same_pred"] or 0.0 for m in ms], weights=ws))
                                        if ws.sum() else None)
            row[n]["n_text_diff"], row[n]["n_text_same"] = int(w.sum()), int(ws.sum())
            row[n]["label"] = label(row[n]["shuffled_dup"], row[n]["shuffled_ctx"])
        res["steps"][str(step)] = row
        print(step, json.dumps(row), flush=True)
        del model
        torch.cuda.empty_cache()
    write_record(out, res, require=(("steps",),))
    return 0


if __name__ == "__main__":
    sys.exit(main())
