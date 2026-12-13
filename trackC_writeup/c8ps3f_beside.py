"""C8′ (s3f), post hoc, beside the read (`/challenge-pr` on #482, finding 5): how foreign is each swapped-in
Adam state, coordinate by coordinate?  CPU, float64, from the saved states; nothing is trained and no gate or label moves.

For a state S and A0's own at 256 (``c4pdf_bk._moments``), per tensor: the Pearson correlation of √v over the
coordinates, and the cosine of Adam's carried direction d = m̂ / (√v̂ + eps) (bias-corrected, the optimiser's betas and
eps).  Reported as the median over tensors in each group (mlp, attention weights, other), for F256's state at 256
(XF's) and T288_3's at 288 (XA's).  Tier 1, description: it says how the v and the carried step differ, not why S differs.  Groups are mapped through
the optimiser's own parameter order (the gate in `c8ps3f_train.py` used `named_parameters()`'s, which is wrong; see
`optimizer_names`), with LayerNorm weights out of "attn".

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


def optimizer_names(model, opt) -> list:
    """Parameter names in the optimiser's own index order (its param groups, decay group first), which is
    NOT ``named_parameters()``'s order: ``c4_train.make_opt`` puts the 2-D weights before the biases and norms
    (CodeRabbit on #482, verified: 75 of 76 positions differ)."""
    pid = {id(p): n for n, p in model.named_parameters()}
    return [pid[id(p)] for g in opt.param_groups for p in g["params"]]


def group_of_name(n: str) -> str:
    """mlp: any MLP parameter (as the gate); attn: an attention-module weight, not a LayerNorm."""
    if ".mlp." in n:
        return "mlp"
    if ".attention." in n and n.endswith(".weight"):
        return "attn"
    return "other"


def sqrt_v_ratio_by_group(sa: dict, sb: dict, group_of) -> dict:
    """The gate's per-group median of per-tensor (Σ√v of b) / (Σ√v of a), with the corrected groups."""
    r: dict = {}
    for i in sa:
        a = float(np.sqrt(np.asarray(sa[i]["exp_avg_sq"].double().cpu())).sum())
        b = float(np.sqrt(np.asarray(sb[i]["exp_avg_sq"].double().cpu())).sum())
        if a > 0:
            r.setdefault(group_of(int(i)), []).append(b / a)
    return {g: float(np.median(v)) for g, v in r.items()}


def omitted(out_dir: Path) -> dict:
    """What the design asked for beside the read and `c8ps3f.read` did not write (CodeRabbit on #482): the CI of
    S(XF − BK_3), and for each run and state the share of items with a positive count at τ 1e-4 and 3e-4, each with
    its CI.  Same items, counts, calibration and bootstrap as the reader (`c8ps3v.boot_idx`, `ci_of`)."""
    from trackC_writeup import c8pn2 as n2
    from trackC_writeup import c8ps1 as s1
    from trackC_writeup import c8ps3f as f
    from trackC_writeup import c8ps3v as v
    items = n2._items()
    cal = v.calibration(items)
    if not all(cal.get("checks", {}).values()):               # as c8ps3f.read: a failed calibration publishes nothing (CodeRabbit on #482)
        raise RuntimeError(f"calibration checks failed: {cal.get('checks')}")
    idx = v.boot_idx(len(items))
    t = s1.BAR_TAU
    c = {r: f.counts(r, items, f.STATES[r], own=True) for r in f.RUNS}
    xf_t = v.s_of(c["XF_3"], cal["twin_early"])
    res = {"against_twin_XF_minus_BK3": {"mean": float(np.mean(xf_t[t])), "ci": v.ci_of(xf_t[t], idx)},
           "share_items_positive": {}}
    for tau in ("0.0001", "0.0003"):
        for r in f.RUNS:
            res["share_items_positive"].setdefault(tau, {})[r] = {
                str(st): {"share": float((c[r][tau][:, i] > 0).mean()),
                          "ci": v.ci_of((c[r][tau][:, i] > 0).astype(float), idx)}
                for i, st in enumerate(f.STATES[r])}
    return res


def run(a) -> int:
    import torch
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_bk as bk
    from trackC_writeup import c8ps3f_train as tf
    from trackC_writeup import c8ps3v_train as tv
    assert (ct.BETAS, ct.EPS) == ((BETA1, BETA2), EPS)
    model = ct.build("cpu")
    names = optimizer_names(model, ct.make_opt(model))
    group_of = lambda i: group_of_name(names[i])      # noqa: E731
    sa = bk._moments("cpu")["state"]
    out = {"reference": "A0's own Adam state at 256 (c4pdf_bk._moments)", "code": Path(__file__).name}
    for key, path, step in (("F256_at_256 (XF's state)", tf.ROOT / tf.REBUILD / "state256.pt", 256),
                            ("T288_3_at_288 (XA's state)", tv.ROOT / tv.REPLAY / "state288.pt", 288)):
        st = torch.load(path, map_location="cpu", weights_only=False)
        if int(st["step"]) != step:
            raise RuntimeError(f"{path} at {st['step']}")
        out[key] = compare(sa, st["opt"]["state"], group_of)
        out[key]["gate_group_medians_corrected"] = sqrt_v_ratio_by_group(sa, st["opt"]["state"], group_of)
    p = Path(a.out)
    p.mkdir(parents=True, exist_ok=True)
    out["omitted_from_the_read"] = omitted(p)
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
