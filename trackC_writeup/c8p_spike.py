"""
trackC_writeup/c8p_spike.py — post hoc, beside C8′ (s3q): every C8′ arm's window loss rise (257–272, over BK_3) against
its kept share of E's counted excess, and the update-space size of (s3q)'s and (s3p)'s m changes (`/challenge-pr` on
#485 round 3, findings 1 and "what held up"). Description only: no bar, no rule, nothing frozen. The shares are read
from each unit's pinned `read.json`; the window numbers from each run's own train log (`c8pn2._log`, as
`c8ps3q._logs_beside`). The update sizes rebuild (s3q)'s δ with the trainer's own `mix_random` (seed 0) and divide each
m change by √v̂ + ε with B_K's 256 v (v̂ = v / (1 − β₂²⁵⁶)).

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    python -m trackC_writeup.c8p_spike --out "$METS_DATA/trackC/c8p/2026-12-16-spike"   # CPU, ≈ 1 min
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from trackC_writeup import c8ps1 as s1

OUT = "trackC/c8p/2026-12-16-spike"
WINDOW, AFTER = (257, 272), (273, 288)
# unit → (read.json under data/trackC/c8p, its pinned sha256 prefix)
READS = {"s3v": ("2026-12-09-s3v", "c306b89b8935"), "s3f": ("2026-12-12-s3f", "4ec7d2029921"),
         "s3g": ("2026-12-14-s3g", "5abe228112d9"), "s3m": ("2026-12-15-s3m", "f1e7573e2fbe"),
         "s3p": ("2026-12-16-s3p", "54ca24b03c29"), "s3q": ("2026-12-16-s3q", "eef6912293fc")}
#   (s3p), (s3q) re-pinned 2026-12-17 after CodeRabbit on #486 (s3p records its inputs; reader edits): every value
#   identical to d4e15de32922 / 5fc0154a6292
#   (s3q) re-pinned 2026-12-16 11:29: re-read with its input set recorded (CodeRabbit on #485 round 4), every value
#   identical to the first read (be3e3032ab15)
# arm → (unit, path to its share of S_E inside that read.json, what it swapped)
ARMS = {"XA_3": ("s3v", ("R_v", "S_A_over_S_E"), "T288_3's whole Adam state"),
        "XF_3": ("s3f", ("R_f", "S_F_over_S_E"), "F256's whole Adam state (another order, 256's age)"),
        "XG_3": ("s3g", ("R_g", "S_G_over_S_E"), "G256's whole Adam state (another order, 256's age)"),
        "XV_3": ("s3m", ("summary", "S_V_over_S_E"), "T288_3's v"),
        "XM_3": ("s3m", ("summary", "S_M_over_S_E"), "T288_3's m"),
        "XMa_3": ("s3p", ("summary", "S_a_over_S_E"), "T288_3's m on attention weights"),
        "XMl_3": ("s3p", ("summary", "S_l_over_S_E"), "T288_3's m on MLPs"),
        "XMr_3": ("s3q", ("summary", "S_r_over_S_E"), "a random m change of the MLP swap's size"),
        "XMo_3": ("s3q", ("summary", "S_o_over_S_E"), "T288_3's m on the 40 other tensors")}


class C8pSpikeRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def window_means(log: dict) -> dict:
    """Mean loss over the window and mean pre-clip ‖g‖ over the 16 updates after; refuses on a missing step."""
    out = {}
    for name, (a, b) in (("window", WINDOW), ("after", AFTER)):
        miss = [s for s in range(a, b + 1) if s not in log]
        if miss:
            raise C8pSpikeRefused(f"log lacks steps {miss[:4]}")
        rows = [log[s] for s in range(a, b + 1)]
        out[name] = {"loss": float(np.mean([r["loss"] for r in rows])),
                     "grad_norm": float(np.mean([r["grad_norm"] for r in rows]))}
    return out


def rank_corr(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's ρ (average ranks for ties), descriptive only."""
    def ranks(v):
        v = np.asarray(v, float)
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[order] = np.arange(len(v), dtype=float)
        for u in np.unique(v):
            idx = v == u
            r[idx] = r[idx].mean()
        return r
    rx, ry = ranks(x), ranks(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def _roots() -> dict:
    from trackC_writeup import c8ps3f as rf
    from trackC_writeup import c8ps3g as rg
    from trackC_writeup import c8ps3m as cm
    from trackC_writeup import c8ps3p as rp
    from trackC_writeup import c8ps3q as rq
    from trackC_writeup import c8ps3v as rv
    return {"XA_3": rv.ROOTS["XA_3"], "XF_3": rf.ROOTS["XF_3"], "XG_3": rg.ROOTS["XG_3"], "XV_3": cm.ROOTS["XV_3"],
            "XM_3": cm.ROOTS["XM_3"], "XMa_3": rp.ROOTS["XMa_3"], "XMl_3": rp.ROOTS["XMl_3"],
            "XMr_3": rq.ROOTS["XMr_3"], "XMo_3": rq.ROOTS["XMo_3"], "E": rv.ROOTS[rv.E], "BK_3": rv.ROOTS[rv.TWIN]}


def _reads() -> dict:
    out = {}
    for u, (d, pin) in READS.items():
        p = s1.DATA / "trackC" / "c8p" / d / "read.json"
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if not sha.startswith(pin):
            raise C8pSpikeRefused(f"{p}: sha256 {sha[:12]}, pinned {pin}")
        out[u] = json.loads(p.read_text())
    return out


def rise_table() -> dict:
    from trackC_writeup import c8pn2 as n2
    reads, roots = _reads(), _roots()
    w = {k: window_means(n2._log(r)) for k, r in roots.items()}
    base = w["BK_3"]
    rows = {}
    for arm in list(ARMS) + ["E"]:
        share = 1.0 if arm == "E" else float(reads[ARMS[arm][0]][ARMS[arm][1][0]][ARMS[arm][1][1]])
        rows[arm] = {"what": "own state (1.58× window)" if arm == "E" else ARMS[arm][2],
                     "unit": "p" if arm == "E" else ARMS[arm][0], "share_of_S_E": share,
                     "window_rise": w[arm]["window"]["loss"] - base["window"]["loss"],
                     "window_loss": w[arm]["window"]["loss"], "grad_after": w[arm]["after"]["grad_norm"]}
    arms = list(ARMS)
    return {"rows": rows, "BK_3": base,
            "spearman_rise_share": rank_corr([rows[a]["window_rise"] for a in arms], [rows[a]["share_of_S_E"] for a in arms]),
            "spearman_grad_share": rank_corr([rows[a]["grad_after"] for a in arms], [rows[a]["share_of_S_E"] for a in arms]),
            "reads": {u: d for u, (d, _) in READS.items()}}


def update_size() -> dict:
    """Per group, ‖Δm / (√v̂ + ε)‖ for (s3q)'s random δ (MLP), T288_3's swap (each group) and B_K's own m."""
    import torch
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_bk as bk
    from trackC_writeup import c8ps3f_beside as fb
    from trackC_writeup import c8ps3m_train as tm
    from trackC_writeup import c8ps3p_train as tp
    from trackC_writeup import c8ps3q_train as tq
    from trackC_writeup import c8ps3v_train as tv
    tm.check_source(bk.REBUILD / "A0" / "resume.pt", tq.OWN_SHA)
    tm.check_source(tq.FOREIGN, tq.FOREIGN_SHA)
    model = ct.build(torch.device("cpu"))
    opt = ct.make_opt(model)
    names = fb.optimizer_names(model, opt)
    groups = tp.groups_of(names, fb.group_of_name)
    own = bk._moments(torch.device("cpu"))
    st = torch.load(tq.FOREIGN, map_location="cpu", weights_only=False)
    if int(st["step"]) != tv.LATE:
        raise C8pSpikeRefused(f"foreign step {st['step']}")
    foreign = st["opt"]
    mixed = tq.mix_random(own, foreign, groups, "mlp")
    ds = tq.delta_stats(own, foreign, mixed, groups, "mlp")
    b2 = ct.BETAS[1]
    bc2 = 1 - b2 ** int(float(next(iter(own["state"].values()))["step"]))
    acc = {g: {"swap": 0.0, "random": 0.0, "own": 0.0} for g in tp.GROUP_COUNTS}
    per = []
    for i in sorted(groups):
        o = own["state"][i][tq.M].double()
        den = (own["state"][i]["exp_avg_sq"].double() / bc2).sqrt() + ct.EPS
        sw = ((foreign["state"][i][tq.M].double() - o) / den).pow(2).sum().item()
        ow = (o / den).pow(2).sum().item()
        g = groups[i]
        acc[g]["swap"] += sw
        acc[g]["own"] += ow
        if g == "mlp":
            rd = ((mixed["state"][i][tq.M].double() - o) / den).pow(2).sum().item()
            acc[g]["random"] += rd
            per.append({"name": names[i], "random_over_swap": (rd / sw) ** 0.5})
    out = {g: {k: v ** 0.5 for k, v in a.items()} for g, a in acc.items()}
    for g in out:
        out[g]["swap_over_own"] = out[g]["swap"] / out[g]["own"]
    out["mlp"]["random_over_swap"] = out["mlp"]["random"] / out["mlp"]["swap"]
    rs = [p["random_over_swap"] for p in per]
    return {"by_group": out, "mlp_per_tensor_random_over_swap": [min(rs), max(rs)], "delta_stats": ds,
            "delta_matches_run": ds == _run_delta(), "v_hat_bias": bc2}


def _run_delta() -> dict:
    from trackC_writeup import c8ps3q as rq
    return json.loads((rq.ROOTS["XMr_3"] / "meta.json").read_text())["mix"]["delta"]


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    from core.records import write_record
    ap = argparse.ArgumentParser(prog="c8p_spike")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    if out != (s1.DATA / OUT).resolve():
        raise C8pSpikeRefused(f"--out {out} is not {s1.DATA / OUT}")
    tab, upd = rise_table(), update_size()
    if not upd["delta_matches_run"]:
        raise C8pSpikeRefused("rebuilt δ's stats differ from XMr_3's meta.json")
    body = {"post_hoc": "beside C8′ (s3q); /challenge-pr on #485 round 3; description only", "code": code_sha(),
            "rise": tab, "update_size": upd}
    write_record(out / "read.json", body, require=(("rise", "rows"), ("update_size", "by_group")),
                 allow_constant={"rise/reads": "names", "update_size/delta_stats": "copied from the run"})
    print(json.dumps({a: {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if k != "what"}
                      for a, r in tab["rows"].items()}, indent=0))
    print(json.dumps({"spearman_rise_share": tab["spearman_rise_share"], "spearman_grad_share": tab["spearman_grad_share"],
                      "update_size": upd["by_group"], "mlp_per_tensor": upd["mlp_per_tensor_random_over_swap"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
