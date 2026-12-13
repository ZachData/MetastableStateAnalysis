"""C8′ (s3f), post hoc, beside the read (`/challenge-pr` on #482, finding 5): how foreign is each swapped-in
Adam state, coordinate by coordinate?  CPU, float64, from the saved states; nothing is trained and no gate or label moves.

For a state S and A0's own at 256 (``c4pdf_bk._moments``), per tensor: the Pearson correlation of √v over the
coordinates, and the cosine of Adam's carried direction d = m̂ / (√v̂ + eps) (bias-corrected, the optimiser's betas and
eps).  Reported as the median over tensors in each group (mlp, attention weights, other), for F256's state at 256
(XF's) and T288_3's at 288 (XA's).  Tier 1, description: it says how the v and the carried step differ, not why S differs.

    python -m trackC_writeup.c8ps3f_beside --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

BETA1, BETA2, EPS = 0.9, 0.95, 1e-8          # c4_train.BETAS, EPS (asserted in `run`)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / den if den > 0 else 0.0


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / den if den > 0 else 0.0


def direction(m: np.ndarray, v: np.ndarray, step: int) -> np.ndarray:
    """Adam's carried direction m̂ / (√v̂ + eps) at update count ``step``."""
    return (m / (1 - BETA1 ** step)) / (np.sqrt(v / (1 - BETA2 ** step)) + EPS)


def compare(sa: dict, sb: dict, group_of) -> dict:
    """``sa``, ``sb``: optimiser ``state`` dicts (index -> {step, exp_avg, exp_avg_sq}); per-group medians of the
    √v correlation, the carried-direction cosine, and the norm ratio of the carried directions (b / a)."""
    if set(sa) != set(sb):
        raise ValueError("states over different parameters")
    out: dict = {}
    for i in sa:
        g = group_of(int(i))
        va, vb = (np.asarray(s[i]["exp_avg_sq"].double().cpu()).ravel() for s in (sa, sb))
        ma, mb = (np.asarray(s[i]["exp_avg"].double().cpu()).ravel() for s in (sa, sb))
        da = direction(ma, va, int(float(sa[i]["step"])))
        db = direction(mb, vb, int(float(sb[i]["step"])))
        r = out.setdefault(g, {"sqrt_v_corr": [], "dir_cos": [], "dir_norm_ratio": []})
        r["sqrt_v_corr"].append(_corr(np.sqrt(va), np.sqrt(vb)))
        r["dir_cos"].append(_cos(da, db))
        r["dir_norm_ratio"].append(float(np.linalg.norm(db) / max(float(np.linalg.norm(da)), 1e-300)))
    return {g: {k: float(np.median(v)) for k, v in d.items()} | {"n_tensors": len(d["dir_cos"])}
            for g, d in out.items()}


def run(a) -> int:
    import torch
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_bk as bk
    from trackC_writeup import c8ps3f_train as tf
    from trackC_writeup import c8ps3v_train as tv
    assert (ct.BETAS, ct.EPS) == ((BETA1, BETA2), EPS)
    names = [n for n, _ in ct.build("cpu").named_parameters()]
    group_of = lambda i: tf._group(i, names)          # noqa: E731
    sa = bk._moments("cpu")["state"]
    out = {"reference": "A0's own Adam state at 256 (c4pdf_bk._moments)", "code": Path(__file__).name}
    for key, path, step in (("F256_at_256 (XF's state)", tf.ROOT / tf.REBUILD / "state256.pt", 256),
                            ("T288_3_at_288 (XA's state)", tv.ROOT / tv.REPLAY / "state288.pt", 288)):
        st = torch.load(path, map_location="cpu", weights_only=False)
        if int(st["step"]) != step:
            raise RuntimeError(f"{path} at {st['step']}")
        out[key] = compare(sa, st["opt"]["state"], group_of)
    p = Path(a.out)
    p.mkdir(parents=True, exist_ok=True)
    tmp = p / "beside_state.json.tmp"
    tmp.write_text(json.dumps(out, indent=1) + "\n")  # json-writer: a post hoc description beside the read
    tmp.replace(p / "beside_state.json")
    print(json.dumps(out, indent=1))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
