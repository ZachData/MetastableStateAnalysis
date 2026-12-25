"""trackC_writeup/x13fn_beside.py — post hoc beside X13 (f)'s neuron split (`/challenge-pr` on #494, finding 1): the
variances the shares R²_uni are shares of. CPU; ``x13fn``'s records hash their producer, so this is a second file.

    python -m trackC_writeup.x13fn_beside           # one record, saved after every state; resumes

Per state and block, on C4's held-out rows: **total**, the MLP input's variance across positions summed over
coordinates; **within**, the same about each token's own mean, over tokens seen ≥ 10 times (in-sample: the context's
share of it); **norm2**, the mean squared norm of that input; and **pre_var**, **pre_norm2**, the same total variance
and squared norm before the MLP's LayerNorm.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

OUT = HERE / "data" / "trackC" / "x13fn" / "2026-12-24" / "beside_variance.json"
CELLS = (("BP", (256, 264, 272, 280, 320)), ("BK", (264, 272, 280)), ("BO", (264,)), ("F", (0, 32, 48, 128)),
         ("A0", (48,)))
MIN_COUNT = 10


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def variances(x: np.ndarray, tok: np.ndarray, min_count: int = MIN_COUNT) -> Dict[str, float]:
    """``x`` (positions, coordinates) and the token id at each position: total variance, the variance about each
    frequent token's mean, and the mean squared norm."""
    x = np.asarray(x, np.float64)
    ids, inv, n = np.unique(tok, return_inverse=True, return_counts=True)
    keep = n[inv] >= min_count
    if not keep.any():
        raise ValueError("no token is frequent enough")
    sums = np.zeros((len(ids), x.shape[1]))
    np.add.at(sums, inv[keep], x[keep])
    resid = x[keep] - sums[inv[keep]] / n[inv[keep]][:, None]
    return {"total": float(((x - x.mean(0)) ** 2).sum(1).mean()),
            "within": float((resid ** 2).sum(1).mean()),
            "total_frequent": float(((x[keep] - x[keep].mean(0)) ** 2).sum(1).mean()),
            "norm2": float((x ** 2).sum(1).mean())}


def measure(path: Path, rows: np.ndarray, batch: int = 4) -> Dict:
    import torch
    from transformers import GPTNeoXForCausalLM
    from core.models import from_pretrained_eager
    from trackC_writeup.x13fn import BLOCKS
    m = from_pretrained_eager(GPTNeoXForCausalLM, str(path), torch_dtype=torch.float32).eval()
    got: Dict[str, List[np.ndarray]] = {f"{w}{l}": [] for l in BLOCKS for w in ("pre", "in")}
    hooks = []
    for l in BLOCKS:
        ln = m.gpt_neox.layers[l].post_attention_layernorm

        def keep(mod, inp, out, l=l):
            got[f"pre{l}"].append(inp[0][:, 1:].reshape(-1, inp[0].shape[-1]).numpy().astype(np.float32))
            got[f"in{l}"].append(out[:, 1:].reshape(-1, out.shape[-1]).numpy().astype(np.float32))

        hooks.append(ln.register_forward_hook(keep))
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            m.gpt_neox(input_ids=torch.from_numpy(rows[i:i + batch]))
    for h in hooks:
        h.remove()
    tok = rows[:, 1:].reshape(-1)
    out: Dict = {}
    for l in BLOCKS:
        v = variances(np.concatenate(got.pop(f"in{l}")), tok)
        pre = np.concatenate(got.pop(f"pre{l}")).astype(np.float64)
        v["pre_var"] = float(((pre - pre.mean(0)) ** 2).sum(1).mean())
        v["pre_norm2"] = float((pre ** 2).sum(1).mean())
        out[str(l)] = v
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from core.records import write_record
    from trackC_writeup.x13f import states
    from trackC_writeup.x13fn import rows
    x = rows()
    rec = json.loads(OUT.read_text()) if OUT.exists() else {"post_hoc": True, "code": code_sha(), "states": {}}
    if rec["code"] != code_sha():
        raise RuntimeError(f"{OUT} was made by other code; not resuming")
    rec.pop("_populated", None)
    for arm, steps in CELLS:
        ck = states(arm)
        for s in steps:
            key = f"{arm}|{s}"
            if key in rec["states"]:
                continue
            t0 = time.time()
            rec["states"][key] = measure(ck[s], x)
            write_record(OUT, rec, require=["states"])
            print(f"{arm} {s:4d}: " + "  ".join(
                f"L{l} total {v['total']:.1f} within {v['within']:.3f} norm2 {v['norm2']:.0f} pre_var {v['pre_var']:.0f} "
                f"pre_norm2 {v['pre_norm2']:.0f}" for l, v in rec["states"][key].items()) + f"  [{time.time() - t0:.0f}s]",
                flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
