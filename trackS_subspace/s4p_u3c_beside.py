"""S4′ U3c, beside (post hoc, after U3c's tables): how flat is each source part of the content score?

U3c read "written" everywhere and no C_emb plant condensed. This asks whether C_emb is merely flat (its own argmax a
near-tie, so it rarely picks anything) or picks keys that are not the partner. Per run, at U3's amended steps, for
every head of layers 1–3 on U3's 64 items (no sink drop: description), over causal rows i ≥ 16:
  * spread ratios: median over rows of range_j(C_emb) / range_j(C) and range_j(C_wr) / range_j(C);
  * C_emb's top-1 margin over its runner-up, in units of its row's range (a flat part has margin ≈ 0).
Description, nothing read; GPU float64, alone on the card. Written 2026-12-18 after U3c's s0 output.

    METS_REPO=$PWD METS_DATA=<main>/data HF_HOME=<HDD_1TB>/mets_data/hf python -m trackS_subspace.s4p_u3c_beside --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from trackS_subspace import s4p_u3 as u3
from trackS_subspace import s4p_u3c as c

ROW_FROM = 16


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def row_stats(C, CE, CW) -> dict:
    """Per causal row i ≥ ROW_FROM: range ratios and C_emb's top-1 margin / range (numpy arrays n × n)."""
    rE, rW, mE = [], [], []
    for i in range(ROW_FROM, C.shape[0]):
        a, e, w = C[i, 1:i + 1], CE[i, 1:i + 1], CW[i, 1:i + 1]
        ra = a.max() - a.min()
        if ra <= 0:
            continue
        rE.append((e.max() - e.min()) / ra)
        rW.append((w.max() - w.min()) / ra)
        s = np.sort(e)
        mE.append((s[-1] - s[-2]) / max(e.max() - e.min(), 1e-300))
    return {"rE": rE, "rW": rW, "mE": mE}


def main(argv=None) -> int:
    import torch
    from core.records import write_record
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    S = Path("/run/media/system/WDS_500/Mets_hdd_storage/s4p/runs")
    res = {"code": code_sha(), "post_hoc": True, "runs": {}}
    for name in u3.QC_RUNS:
        run = S / name
        torch_, device, cfg, lhash, items, ids, grid, L = u3._items(run)
        st = json.loads((out / name / "steps.json").read_text())
        rows = {}
        for s in st["amended"]["steps"]:
            w = u3._weights(run, s, None, cfg["arm"], device)
            acc = {l: {"rE": [], "rW": [], "mE": []} for l in u3.PLANT_LAYERS}
            for p in items:
                keep: dict = {}
                with torch.no_grad():
                    c.forward_src(w, torch.tensor(ids[p], device=device), None, keep)
                    for l in u3.PLANT_LAYERS:
                        hh, hE, hW = keep[l]
                        for g in range(w[f"blocks.{l}.attn.W_Q"].shape[0]):
                            M, u = c._Mu(w, l, g)
                            C, CE, CW = (t.cpu().numpy() for t in c.content_parts(hh, hE, hW, M, u))
                            r = row_stats(C, CE, CW)
                            for k in r:
                                acc[l][k] += r[k]
            rows[str(s)] = {str(l): {k: float(np.median(v)) for k, v in acc[l].items()} for l in acc}
            print(name, s, json.dumps(rows[str(s)]), flush=True)
        res["runs"][name] = rows
    res["n_runs"] = len(res["runs"])
    write_record(out / "beside_src_spread.json", res, require=["n_runs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
