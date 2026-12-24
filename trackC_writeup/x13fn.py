"""trackC_writeup/x13fn.py — X13 (f): how much of blocks 3–5's neuron activations the current token, and the previous
and current token, fix, around each transient's onset (``design-X13fn.md``). CPU forward passes; tier 1, description.

    python -m trackC_writeup.x13fn run     # one record per arm, saved after every state; resumes
    python -m trackC_writeup.x13fn read    # the table -> reading.json

R² is cross-validated between row parities, with group means shrunk toward their parent (k = 2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

OUT = HERE / "data" / "trackC" / "x13fn" / "2026-12-24"
EARLY = (0, 16, 32, 48, 64, 128, 256, 512, 1000, 4000)
BRANCH = (256, 264, 272, 280, 288, 320, 384)
STATES = {"F": EARLY, "A0": EARLY, "BP": BRANCH, "BK": BRANCH, "BO": BRANCH}
BLOCKS = (3, 4, 5)
N_DIR, K_SHRINK, N_ROWS, ROW = 256, 2.0, 64, 2048
CHUNK = 512                                   # units scored at once


class X13fnError(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- pure

class Folds:
    """The token groups of the two row-parity folds, for one token matrix (rows, positions). Position 0 of every row
    is dropped (no previous token). Built once; applied to any (tokens, units) array in the same order."""

    def __init__(self, ids: np.ndarray, vocab: int = 1 << 20):
        rows, T = ids.shape
        cur = ids[:, 1:].reshape(-1).astype(np.int64)
        prev = ids[:, :-1].reshape(-1).astype(np.int64)
        self.fold = np.repeat(np.arange(rows) % 2, T - 1)
        self.uni = np.unique(cur, return_inverse=True)[1].ravel()
        self.bi = np.unique(prev * vocab + cur, return_inverse=True)[1].ravel()
        self.n = len(cur)

    def r2(self, y: np.ndarray, k: float = K_SHRINK) -> Tuple[np.ndarray, np.ndarray]:
        """(R²_uni, R²_bi) per column of y (n tokens, units), averaged over the two directions."""
        if y.shape[0] != self.n:
            raise X13fnError(f"{y.shape[0]} activations for {self.n} positions")
        u_sum = b_sum = None
        out = [0.0, 0.0]
        for fit in (0, 1):
            a, t = self.fold == fit, self.fold != fit
            ya, yt = y[a].astype(np.float64), y[t].astype(np.float64)
            mu = ya.mean(0)
            den = ((yt - mu) ** 2).sum(0)
            den[den == 0] = np.inf                      # a constant unit reads 1 - 0/inf = 1; marked below
            flat = ~np.isfinite(den)
            u_sum, u_n = _group_sums(self.uni[a], ya, int(self.uni.max()) + 1)
            pu = (u_sum[self.uni[t]] + k * mu) / (u_n[self.uni[t]] + k)[:, None]
            b_sum, b_n = _group_sums(self.bi[a], ya, int(self.bi.max()) + 1)
            # the parent of a bigram is the unigram prediction for its current token
            pb = (b_sum[self.bi[t]] + k * pu) / (b_n[self.bi[t]] + k)[:, None]
            for i, p in enumerate((pu, pb)):
                r = 1.0 - ((yt - p) ** 2).sum(0) / den
                r[flat] = np.nan
                out[i] = out[i] + r / 2
        return out[0], out[1]


def _group_sums(g: np.ndarray, y: np.ndarray, n_groups: int) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(g, kind="stable")
    gs = g[order]
    starts = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
    s = np.zeros((n_groups, y.shape[1]))
    s[gs[starts]] = np.add.reduceat(y[order], starts, axis=0)
    return s, np.bincount(g, minlength=n_groups).astype(np.float64)


def summary(folds: Folds, y: np.ndarray, chunk: int = CHUNK) -> Dict[str, float]:
    uni, gain = [], []
    for lo in range(0, y.shape[1], chunk):
        u, b = folds.r2(y[:, lo:lo + chunk])
        uni.append(u)
        gain.append(b - u)
    uni, gain = np.concatenate(uni), np.concatenate(gain)
    ok = np.isfinite(uni)
    if not ok.any():
        raise X13fnError("every unit is constant")
    return {"uni": float(np.median(uni[ok])), "gain": float(np.median(gain[ok])), "n": int(ok.sum()),
            "uni_q90": float(np.quantile(uni[ok], 0.9)), "gain_q90": float(np.quantile(gain[ok], 0.9))}


def directions(d: int, block: int) -> np.ndarray:
    rng = np.random.default_rng(20261224 + block)
    V = rng.standard_normal((d, N_DIR))
    return V / np.linalg.norm(V, axis=0)


# ---------------------------------------------------------------- the passes

def rows() -> np.ndarray:
    from trackC_writeup import c4peg_g as g
    return g.held_rows()[:N_ROWS, :ROW]


def activations(path: Path, x: np.ndarray, batch: int = 4) -> Dict[str, np.ndarray]:
    """For each block: the neurons' post-GELU activations and the MLP input, (rows·(ROW−1), units), position 0
    dropped, float16 (the medians do not move at that precision; checked in the tests)."""
    import torch
    from transformers import GPTNeoXForCausalLM
    from core.models import from_pretrained_eager
    m = from_pretrained_eager(GPTNeoXForCausalLM, str(path), torch_dtype=torch.float32).eval()
    got: Dict[str, List[np.ndarray]] = {f"{w}{l}": [] for l in BLOCKS for w in ("in", "a")}
    hooks = []
    for l in BLOCKS:
        mlp = m.gpt_neox.layers[l].mlp

        def keep(key):
            return lambda mod, inp, out: got[key].append(
                (inp[0] if key.startswith("in") else out)[:, 1:].reshape(-1, out.shape[-1] if key.startswith("a")
                                                                         else inp[0].shape[-1]).half().numpy())

        hooks.append(mlp.register_forward_hook(keep(f"in{l}")))
        hooks.append(mlp.act.register_forward_hook(keep(f"a{l}")))
    with torch.no_grad():
        for i in range(0, len(x), batch):
            m.gpt_neox(input_ids=torch.from_numpy(x[i:i + batch]))
    for h in hooks:
        h.remove()
    return {k: np.concatenate(v) for k, v in got.items()}


def measure(path: Path, x: np.ndarray, folds: Folds) -> Dict:
    acts = activations(path, x)
    out: Dict = {}
    for l in BLOCKS:
        V = directions(acts[f"in{l}"].shape[1], l).astype(np.float32)
        out[str(l)] = {"neurons": summary(folds, acts.pop(f"a{l}")),
                       "directions": summary(folds, acts.pop(f"in{l}").astype(np.float32) @ V)}
    return out


def run(out: Path, arms: Sequence[str]) -> None:
    from core.records import write_record
    from trackC_writeup.x13f import states
    x = rows()
    folds = Folds(x)
    inputs = {"rows": hashlib.sha256(x.tobytes()).hexdigest()[:12]}
    for arm in arms:
        p = out / f"{arm}.json"
        rec = json.loads(p.read_text()) if p.exists() else {"arm": arm, "code": code_sha(), "inputs": inputs,
                                                            "states": {}}
        if rec["code"] != code_sha() or rec["inputs"] != inputs:
            raise X13fnError(f"{p} was made by other code or inputs; not resuming")
        rec.pop("_populated", None)
        ck = states(arm)
        for s in STATES[arm]:
            if str(s) in rec["states"]:
                continue
            t0 = time.time()
            rec["states"][str(s)] = measure(ck[s], x, folds)
            write_record(p, rec, require=["states"])
            r = rec["states"][str(s)]
            print(f"{arm} {s:5d}: " + "  ".join(
                f"L{l} uni {r[l]['neurons']['uni']:.3f} gain {r[l]['neurons']['gain']:+.3f} (dir "
                f"{r[l]['directions']['uni']:.3f} {r[l]['directions']['gain']:+.3f})" for l in r)
                + f"  [{time.time() - t0:.0f}s]", flush=True)


def read(out: Path) -> Dict:
    from core.records import write_record
    res: Dict = {"design": "trackC_writeup/design-X13fn.md", "code": code_sha(), "records": {}, "arms": {}}
    for arm, want in STATES.items():
        body = (out / f"{arm}.json").read_bytes()
        rec = json.loads(body)
        if rec["code"] != code_sha():
            raise X13fnError(f"{arm}.json was written by code {rec['code']}, not {code_sha()}")
        missing = [s for s in want if str(s) not in rec["states"]]
        if missing:
            raise X13fnError(f"{arm}.json lacks state(s) {missing}; `run` resumes")
        res["records"][arm] = hashlib.sha256(body).hexdigest()[:12]
        res["arms"][arm] = {str(s): rec["states"][str(s)] for s in want}
    res["values"] = [b["neurons"]["uni"] for a in res["arms"].values() for s in a.values() for b in s.values()]
    write_record(out / "reading.json", res, require=["values"])
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--arms", nargs="*", default=list(STATES))
    a = ap.parse_args(argv)
    if a.cmd == "run":
        os.environ["HF_HUB_OFFLINE"] = "1"
        a.out.mkdir(parents=True, exist_ok=True)
        run(a.out, a.arms)
        return 0
    res = read(a.out)
    for arm, v in res["arms"].items():
        for s, r in v.items():
            print(f"{arm:3s} {s:>5s}: " + "  ".join(f"L{l} {r[l]['neurons']['uni']:.3f}/{r[l]['neurons']['gain']:+.3f}"
                                                     for l in r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
