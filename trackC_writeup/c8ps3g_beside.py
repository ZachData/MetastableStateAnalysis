"""C8′ (s3g), beside the read (`design-C8ps3g.md` "Beside"; no rule, no label moves): how close is each foreign Adam
state to A0's own at 256, coordinate by coordinate, and the items (s3f)'s reviews asked for after its read, written
here with the read's own run.  CPU, float64, from the saved states and the arms' stored records.

* closeness, per state (G256's at 256 = XG's, F256's at 256 = XF's, T288_3's at 288 = XA's) against A0's own at 256
  (``c4pdf_bk._moments``): the median over tensors, by group, of the √v correlation, the carried-direction cosine and its
  norm ratio (`c8ps3f_beside.compare`), and the gate's group medians; groups through the optimiser's own parameter order;
* S per state (XF's, XA's from the pinned reads, XG's from this unit's record) set beside the closeness: three points, a rank;
* S(XG − BK_3) and the share of items with a positive count at τ 1e-4 and 3e-4 per state, each with its CI.

    python -m trackC_writeup.c8ps3g_beside --out "$METS_DATA/trackC/c8p/2026-12-14-s3g"
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from trackC_writeup import c8ps3f_beside as fb


def rank_table(closeness: dict, s_of_e: dict) -> dict:
    """Three points set side by side: for each closeness measure (a per-state scalar, the mean over the groups'
    medians), the states ordered from closest to A0's own to farthest, and S/S_E in the same order.  A rank, not a
    dose-response: three states differ in age, order and lineage."""
    out = {}
    for k in ("sqrt_v_corr", "dir_cos"):
        score = {s: float(np.mean([g[k] for g in c.values() if isinstance(g, dict) and k in g]))
                 for s, c in closeness.items()}
        order = sorted(score, key=lambda s: -score[s])
        out[k] = {"score": score, "closest_first": order, "S_over_S_E": [s_of_e[s] for s in order],
                  "S_falls_with_distance": bool(all(s_of_e[order[i]] >= s_of_e[order[i + 1]] for i in range(len(order) - 1)))}
    return out


def run(a) -> int:
    import torch
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_bk as bk
    from trackC_writeup import c8pn2 as n2
    from trackC_writeup import c8ps1 as s1
    from trackC_writeup import c8ps3g as g
    from trackC_writeup import c8ps3g_train as tg_
    from trackC_writeup import c8ps3f_train as tf_
    from trackC_writeup import c8ps3v as v
    from trackC_writeup import c8ps3v_train as tv
    assert (ct.BETAS, ct.EPS) == ((fb.BETA1, fb.BETA2), fb.EPS)
    out_dir = Path(a.out).resolve()
    if out_dir != (s1.DATA / g.OUT).resolve():
        raise RuntimeError(f"--out {out_dir} is not {s1.DATA / g.OUT}")
    model = ct.build("cpu")
    names = fb.optimizer_names(model, ct.make_opt(model))
    group_of = lambda i: fb.group_of_name(names[i])      # noqa: E731
    sa = bk._moments("cpu")["state"]
    states = {"XG (G256 at 256)": (tg_.ROOT / tg_.REBUILD / "state256.pt", 256),
              "XF (F256 at 256)": (tf_.ROOT / tf_.REBUILD / "state256.pt", 256),
              "XA (T288_3 at 288)": (tv.ROOT / tv.REPLAY / "state288.pt", 288)}
    out = {"reference": "A0's own Adam state at 256 (c4pdf_bk._moments)", "code": Path(__file__).name}
    closeness = {}
    for key, (path, step) in states.items():
        st = torch.load(path, map_location="cpu", weights_only=False)
        if int(st["step"]) != step:
            raise RuntimeError(f"{path} at {st['step']}")
        c = fb.compare(sa, st["opt"]["state"], group_of)
        c["gate_group_medians"] = fb.sqrt_v_ratio_by_group(sa, st["opt"]["state"], group_of)
        out[key] = c
        out.setdefault("state_files_sha256_12", {})[key] = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
        closeness[key] = {k: v_ for k, v_ in c.items() if k != "gate_group_medians"}
    rd = lambda rel: json.loads((s1.DATA / rel).read_text())      # noqa: E731
    out["read_json_sha256_12"] = hashlib.sha256((s1.DATA / g.OUT / "read.json").read_bytes()).hexdigest()[:12]   # the S side's identity (the read does not record the checkpoint's)
    r_g, r_f, r_a = rd(g.OUT + "/read.json"), rd(g.S3F_READ[0]), rd(g.S3V_READ[0])
    s_over = {"XG (G256 at 256)": r_g["R_g"]["S_G_over_S_E"], "XF (F256 at 256)": r_f["R_f"]["S_F_over_S_E"],
              "XA (T288_3 at 288)": r_a["R_v"]["S_A"] / r_g["R_g"]["S_E"]}
    out["S_over_S_E"] = s_over
    out["rank"] = rank_table(closeness, s_over)
    items = n2._items()
    cal = v.calibration(items)
    if not all(cal.get("checks", {}).values()):
        raise RuntimeError(f"calibration checks failed: {cal.get('checks')}")
    idx = v.boot_idx(len(items))
    t = s1.BAR_TAU
    c = {r: g.counts(r, items, g.STATES[r], own=True) for r in g.RUNS}
    xg_t = v.s_of(c["XG_3"], cal["twin_early"])
    om = {"against_twin_XG_minus_BK3": {"mean": float(np.mean(xg_t[t])), "ci": v.ci_of(xg_t[t], idx)},
          "share_items_positive": {}}
    for tau in ("0.0001", "0.0003"):
        for r in g.RUNS:
            om["share_items_positive"].setdefault(tau, {})[r] = {
                str(st): {"share": float((c[r][tau][:, i] > 0).mean()),
                          "ci": v.ci_of((c[r][tau][:, i] > 0).astype(float), idx)}
                for i, st in enumerate(g.STATES[r])}
    out["items"] = om
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "beside_state.json.tmp"
    tmp.write_text(json.dumps(out, indent=1) + "\n")  # json-writer: a description beside the read
    tmp.replace(out_dir / "beside_state.json")
    print(json.dumps({"S_over_S_E": s_over, "rank": out["rank"]}, indent=1))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
