"""
trackC_writeup/c8ps2g.py — C8′ (s2)'s answer to `/challenge-pr` on #472, finding 2 (post hoc, described):
is (s2)'s "calming" (c_g over the whole model) the gradient moving into the embeddings? Short re-runs
log c_g and f **per group** (B0 … B5, E, and the blocks together) over the windows only: T 257–304, E
257–288, L 289–304 branched from (s2)'s T state at 288. The update is (s2)'s ``step_stats`` unchanged.
Also the twin's raw λ at 272, the matched state for E's 272 (finding 7).

    python -m trackC_writeup.c8ps2g train --run T|E|L     # ≈ 23, 15, 8 GPU-min
    python -m trackC_writeup.c8ps2g lam272 --out <dir>    # ≈ 1 GPU-min
    python -m trackC_writeup.c8ps2g read --out <dir>      # CPU
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from core import train_guard as tg
from trackA_force.a1a import REPO
from trackC_writeup import c8ps2 as s2

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/s2g")
UNTIL = {"T": 304, "E": 288, "L": 304}
GROUPS = ("B0", "B1", "B2", "B3", "B4", "B5", "E", "blocks")


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps2g.py").read_bytes()).hexdigest()[:12]


class GStats(s2.Stats):
    """(s2)'s statistics plus c_g and f within each group and over the six blocks together."""

    def take(self, g, g_half, u, rows: int) -> dict:
        import torch
        extra = {}
        if self.prev_g is not None:
            for grp in GROUPS:
                idx = [i for i, x in enumerate(self.groups) if (x == grp if grp != "blocks" else x != "E")]
                a = [g[i] for i in idx]
                b = [self.prev_g[i] for i in idx]
                den = math.sqrt(self._dot(a, a) * self._dot(b, b))
                both = diff = 0
                for x, y in zip(a, b):
                    nz = (x != 0) & (y != 0)
                    both += int(nz.sum())
                    diff += int((nz & (torch.sign(x) != torch.sign(y))).sum())
                extra[grp] = {"c_g": self._dot(a, b) / den if den else float("nan"),
                              "f": diff / both if both else float("nan"),
                              "sq": self._dot(a, a)}
        out = super().take(g, g_half, u, rows)
        if extra:
            out["group"] = extra
        return out


def train(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_train as pt
    from trackC_writeup import c8_causal as cc8
    from trackC_writeup import c8pm_train as mt
    from trackC_writeup import c8pn2_train as t3
    run = a.run
    orig = s2.check_origs()[run]
    d = ROOT / run
    d.mkdir(parents=True, exist_ok=True)
    tg.refuse_if_marked(d)
    if (d / "train_log.jsonl").exists():
        raise s2.C8ps2Refused(f"{d}: a partial run exists")
    torch_, device = ct._torch()
    rows = ct.open_rows(ct.ROOT)
    perm = t3.order3()
    hook = mt.check_hook(rows, perm)
    if hook["perm_sha256"] != orig["perm_sha256"]:
        raise s2.C8ps2Refused("not the originals' order")
    if run == "L":
        st0 = torch.load(s2.run_dir("T") / "state288.pt", map_location=device, weights_only=False)
        model = pt._load_a0_256(device)
        opt = ct.make_opt(model)
        model.load_state_dict(st0["model"])
        opt.load_state_dict(st0["opt"])
        s0 = int(st0["step"])
    else:
        model, opt, s0 = cc8._init_state("BKup", device, d)
    ct._jdump(d / "meta.json", {"code": code_sha(), "s2_code": s2.code_sha(), "run": run, "from": s0,
                                "until": UNTIL[run], "n_micro": orig["n_micro"], "compile": orig["compile"]})
    fwd = torch.compile(model) if orig["compile"] else model
    st = GStats([n for n, _ in model.named_parameters()])
    log = (d / "train_log.jsonl").open("a")
    t0 = time.time()
    for s in range(s0 + 1, UNTIL[run] + 1):
        x = torch.from_numpy(mt.batch_of(rows, perm, s - 1).astype(np.int64)).to(device, non_blocking=True)
        r = s2.step_stats(fwd, model, opt, x, s2.rate(run, s) * ct.PEAK, orig["n_micro"], st)
        if not math.isfinite(r["loss"]):
            tg.mark_refused(d, first_bad=s, reason="non-finite loss")
            raise tg.TrainRefused(f"{run} step {s}: loss {r['loss']}")
        log.write(json.dumps({"step": s, **r}) + "\n")  # json-writer: per-update JSONL log
        log.flush()
        if s % 8 == 0:
            print(json.dumps({"run": run, "step": s, "wall_s": round(time.time() - t0)}), flush=True)
    log.close()
    tg.mark_done(d, UNTIL[run])
    return 0


def lam272(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c8_sharp as sh
    out = Path(a.out)
    torch, device = ct._torch()
    x, xh = sh.held_batch(device)
    ck = s2.run_dir("T") / "ckpt" / "step272"
    m = cr.load_local(ck, device)
    for p in m.parameters():
        p.requires_grad_(True)
    op, params = sh.hvp_fn(m, x)
    rec = {"run": "T", "step": 272, "what": "raw", "ckpt": str(ck), "batch_sha256": xh, "code": code_sha(),
           **sh.power(op, params)}
    (out / "lam272.json").write_text(json.dumps(rec) + "\n")  # json-writer: one λ, beside
    print(json.dumps({k: rec[k] for k in ("mu", "bottom_ritz", "iters", "converged")}))
    return 0


def read(a) -> int:
    from core.records import write_record
    out = Path(a.out)
    for r in UNTIL:                                  # #472 review 2, finding 4: the guard readers call
        tg.check_readable(ROOT / r, UNTIL[r])
    lg = {r: {x["step"]: x for x in map(json.loads, (ROOT / r / "train_log.jsonl").read_text().splitlines())}
          for r in UNTIL}
    res = {}
    for key in ("c_g", "f"):
        for grp in GROUPS:
            def wm(r, w):
                return float(np.mean([lg[r][s]["group"][grp][key] for s in range(w[0], w[1] + 1)]))
            e, te, l_, tl = wm("E", s2.W_E), wm("T", s2.W_E), wm("L", s2.W_L), wm("T", s2.W_L)
            res.setdefault(key, {})[grp] = {"E": e, "T_on_E": te, "dE": e - te, "L": l_, "T_on_L": tl, "dL": l_ - tl}
    share = {}
    for r, w in (("T", s2.W_E), ("E", s2.W_E), ("L", s2.W_L)):
        tot = np.array([sum(lg[r][s]["group"][gg]["sq"] for gg in GROUPS[:7]) for s in range(w[0], w[1] + 1)])
        share[r] = {gg: float(np.mean([lg[r][s]["group"][gg]["sq"] for s in range(w[0], w[1] + 1)] / tot))
                    for gg in GROUPS[:7]}
    # the whole-model c_g of these re-runs against (s2)'s, the same updates: one re-run's spread
    s2log = {r: {x["step"]: x for x in map(json.loads, (s2.run_dir(r) / "train_log.jsonl").read_text().splitlines())
                 if "step" in x} for r in UNTIL}
    rerun = {r: float(np.mean([abs(lg[r][s]["c_g"] - s2log[r][s]["c_g"]) for s in range(w[0], w[1] + 1)]))
             for r, w in (("T", s2.W_E), ("E", s2.W_E), ("L", s2.W_L))}
    body = {"code": code_sha(), "s2_code": s2.code_sha(), "post_hoc": "answer to /challenge-pr on #472, finding 2",
            "window_means": res, "grad_sq_share": share, "whole_c_g_rerun_mean_abs_diff": rerun,
            "lam272": json.loads((out / "lam272.json").read_text()) if (out / "lam272.json").exists() else None}
    write_record(out / "groups.json", body, require=(("window_means",),))
    print(json.dumps({"c_g": {g: [round(v["E"], 3), round(v["T_on_E"], 3), round(v["dE"], 3), round(v["dL"], 3)]
                              for g, v in res["c_g"].items()},
                      "share_E": {g: round(v, 3) for g, v in share["E"].items()},
                      "share_T": {g: round(v, 3) for g, v in share["T"].items()}, "rerun": rerun}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8ps2g")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train").add_argument("--run", required=True, choices=tuple(UNTIL))
    for n in ("lam272", "read"):
        sub.add_parser(n).add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"train": train, "lam272": lam272, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
