"""
Audit (2026-12-30, the user's "More audit"): the timeline's weights-only rows on pythia-410m seed 0, E7 (relative
weight change) and E8 (the spectral tail exponent alpha), rebuilt from the released weight files by code that
imports none of A3's. Written from `a3_weights.py`'s docstring and the paper's appendix D: per layer and matrix type
(QKV, attention output, MLP in, MLP out; weights, not biases), E7 = ||W_t - W_0||_F / ||W_0||_F, and E8 = the
exponent of a continuous power law fitted by maximum likelihood to the tail of the eigenvalues of the smaller Gram
(the squared singular values), the tail's lower cut chosen by the least Kolmogorov-Smirnov distance over tails of at
least 10 eigenvalues (Clauset, Shalizi and Newman 2009). Median over the 24 layers, then over the four types.
Compared with A3 unit 5's stored series; dated by the half-point locator of `audit1230_order` (E8 also from its
peak). Tier 1; scores nothing.

    python -m trackC_writeup.audit1230_weights measure      # one record per step; resumes
    python -m trackC_writeup.audit1230_weights read
"""
import argparse
import json
from pathlib import Path

import numpy as np

from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup.audit1228_ov import weights
from trackC_writeup.audit1230_order import A3, STEPS, half_point

REPO = Path(__file__).resolve().parent.parent
HUB = REPO / "data" / "hf" / "hub" / "models--EleutherAI--pythia-410m"
OUT = REPO / "data" / "trackC" / "audit1230" / "weights"
TYPES = {"qkv": "attention.query_key_value", "o": "attention.dense", "mlp_in": "mlp.dense_h_to_4h",
         "mlp_out": "mlp.dense_4h_to_h"}
LAYERS, MIN_TAIL = 24, 10


def snapshot(step: int) -> Path:
    return HUB / "snapshots" / (HUB / "refs" / f"step{step}").read_text().strip()


def tail_alpha(lam: np.ndarray) -> float:
    """Clauset et al.'s fit: for each candidate cut x_min (tails of >= MIN_TAIL values), alpha = 1 + n / sum
    ln(x / x_min) and the KS distance between the tail's empirical CDF and the fitted one; the alpha of the least
    distance."""
    lg = np.log(np.sort(lam[lam > 0]))
    n = len(lg)
    i = np.arange(n - MIN_TAIL + 1)[:, None]                  # candidate cuts
    j = np.arange(n)[None, :]
    m = n - i                                                  # tail sizes
    a = 1 + m[:, 0] / (np.cumsum(lg[::-1])[::-1][i[:, 0]] - m[:, 0] * lg[i[:, 0]])
    rel = np.where(j >= i, lg[None, :] - lg[i], 0.0)
    fit = 1 - np.exp((1 - a)[:, None] * rel)
    emp = (j - i) / m
    gap = np.maximum(np.abs(fit - emp), np.abs(fit - emp - 1 / m))
    d = np.where(j >= i, gap, -np.inf).max(1)
    return float(a[int(np.argmin(d))])


def code_sha() -> str:
    here = Path(__file__)
    return fingerprint(__file__, here.with_name("audit1228_ov.py"), here.with_name("audit1230_order.py"))


def matrices(step: int) -> dict:
    sd = weights(snapshot(step))
    return {(t, l): sd[f"gpt_neox.layers.{l}.{name}.weight"].double().numpy()
            for t, name in TYPES.items() for l in range(LAYERS)}


def measure() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    w0 = matrices(0)
    for step in STEPS:
        path = OUT / f"step{step}.json"
        if path.exists() and json.loads(path.read_text())["code"] == code_sha():
            continue
        w = matrices(step)
        rec = {t: {"e7": [float(np.linalg.norm(w[t, l] - w0[t, l]) / np.linalg.norm(w0[t, l]))
                          for l in range(LAYERS)],
                   "e8": [tail_alpha(np.linalg.svd(w[t, l], compute_uv=False) ** 2) for l in range(LAYERS)]}
               for t in TYPES}
        write_record(path, {**rec, "code": code_sha()}, require=tuple(TYPES))
        print(step, flush=True)


def from_peak(v: list) -> dict:
    """E8 measured from its peak at steps <= 4000: the fall from the peak, its largest value at steps <= 4000 the
    reference, the first step after the peak reaching half of it the date."""
    upto = [i for i, s in enumerate(STEPS) if s <= 4000]
    p = max(upto, key=lambda i: v[i])
    fall = {i: v[p] - v[i] for i in upto if i >= p}
    ref = max(fall.values())
    return {"peak": STEPS[p], "ref": ref, "date": next(STEPS[i] for i in sorted(fall) if fall[i] >= ref / 2)}


def read() -> None:
    recs = [json.loads((OUT / f"step{s}.json").read_text()) for s in STEPS]
    if any(r["code"] != code_sha() for r in recs):
        raise SystemExit("a record is of another code; run `measure`")
    stored = json.loads(A3.read_text())["rows"]
    out: dict = {"code": code_sha(), "steps": STEPS, "rows": {}}
    for k, sign in (("E7", 1), ("E8", -1)):
        v = [float(np.median([np.median(r[t][k.lower()]) for t in TYPES])) for r in recs]
        a3 = [float(y) for y in stored[k]["series"]]
        row = {"series": v, "a3_series": a3, "date": half_point(v, sign)[0], "a3_date": half_point(a3, sign)[0],
               "max_abs_diff": float(np.max(np.abs(np.subtract(v, a3)))),
               "max_rel_diff": float(np.max(np.abs(np.subtract(v, a3)) / np.maximum(np.abs(a3), 1e-12)))}
        if k == "E8":
            row["from_peak"] = from_peak(v)
        out["rows"][k] = row
        print(k, "date", row["date"], "A3", row["a3_date"], "| max |diff|", f"{row['max_abs_diff']:.2e}",
              f"rel {row['max_rel_diff']:.2e}", "| series", [round(x, 3) for x in v[:13]], row.get("from_peak", ""))
    write_record(OUT.parent / "weights.json", out, require=("rows",))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["measure", "read"])
    {"measure": measure, "read": read}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
