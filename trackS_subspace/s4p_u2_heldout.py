"""
trackS_subspace/s4p_u2_heldout.py — beside S4′ U2 (description; not one of the design's rules).

The design's stability rule reads each run's held-out loss: plain cross-entropy over every target of the
held-out docs. A Hapax run never trains on the ≈ 27 % of targets whose bigram already occurred earlier in
the sequence, so its plain held-out loss can rise while its own objective falls. This splits the held-out
loss at each checkpoint into the targets Hapax drops (``hapax_mask``) and those it keeps, per run, so the
rule's "unstable" can be read against the run's own objective. A new module so that `s4p_train.py` and
`s4p_u2.py`, whose hashes key the running queue's records, stay untouched.

    METS_DATA=<main>/data python -m trackS_subspace.s4p_u2_heldout --runs Tu4_plain_s0 Tu4_hapax_s0
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

RUNS = Path("/run/media/system/WDS_500/Mets_hdd_storage/s4p/runs")
OUT = Path("/run/media/system/WDS_500/Mets_hdd_storage/s4p/u2_read/beside_heldout")
WANT = (500, 1000, 2000, 3343, 4794, 6300, 7194, 8235, 10318, 12600, 15000, 17700, 20290, 25800, 31800, 37800)


def steps_of(run: Path, every: bool = False) -> list:
    """The saved checkpoint nearest each wanted step (the runs share one grid), or every saved one."""
    have = sorted(int(f.stem[4:]) for f in (run / "ckpt").glob("step*.pt"))
    return have if every else sorted({min(have, key=lambda h: abs(h - w)) for w in WANT})


def max_rise(rows: list, key: str, until: int = 20_000) -> dict:
    """The design's stability statistic on ``key``: the largest ratio − 1 of a checkpoint's value to the
    running minimum before it, over checkpoints before ``until``; and where it first exceeds 5 %."""
    m, mx, first = float("inf"), 0.0, None
    for r in rows:
        if r["step"] >= until:
            break
        m = min(m, r[key])
        x = r[key] / m - 1
        mx = max(mx, x)
        if x > 0.05 and first is None:
            first = r["step"]
    return {"max_rise": mx, "first_over_5pct": first}


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def split_loss(w, ids_list, device) -> dict:
    """Mean held-out CE over all targets (the log's ``heldout``: a mean of per-doc means), and the
    token-pooled CE over Hapax-dropped and kept targets."""
    import torch
    import torch.nn.functional as F
    from trackS_subspace import s4p_train as t
    per_doc, dropped, kept = [], [], []
    with torch.no_grad():
        for x in ids_list:
            xt = torch.tensor([x], device=device)
            ce = F.cross_entropy(t.fwd_train(w, xt)[0, :-1], xt[0, 1:], reduction="none")
            m = t.hapax_mask(xt)[0]
            per_doc.append(float(ce.mean()))
            dropped.append(ce[m].double().cpu().numpy())
            kept.append(ce[~m].double().cpu().numpy())
    d, k = np.concatenate(dropped), np.concatenate(kept)
    return {"heldout": float(np.mean(per_doc)), "dropped": float(d.mean()), "kept": float(k.mean()),
            "dropped_share": float(d.size / (d.size + k.size))}


def main(argv: Optional[Sequence[str]] = None) -> int:
    import torch
    from core.records import write_record
    from trackS_subspace import s4
    from trackS_subspace import s4p_train as t
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--all", action="store_true", help="every saved checkpoint (else 16 sampled)")
    a = ap.parse_args(argv)
    tok, _ = s4.toy_tokenizer("R2")
    ids, hsha = t.heldout_ids(tok)
    dev = torch.device("cpu")
    for run in a.runs:
        logged = {json.loads(l)["step"]: json.loads(l)["heldout"] for l in (RUNS / run / "log.jsonl").read_text().splitlines()}
        rows = []
        for s in steps_of(RUNS / run, a.all):
            r = split_loss(t.load_ckpt(RUNS / run, s, dev), ids, dev)
            r["step"], r["logged_heldout"] = s, logged.get(s)
            rows.append(r)
            if not a.all:
                print(run, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
        err = max(abs(r["heldout"] - r["logged_heldout"]) for r in rows if r["logged_heldout"] is not None)
        rows = [r for r in rows if r["step"] > 0]
        rise = {k: max_rise(rows, k) for k in ("heldout", "kept", "dropped")}
        print(run, json.dumps(rise), flush=True)
        rec = {"code": code_sha(), "run": run, "heldout_sha": hsha, "rows": rows, "rise_before_20000": rise,
               "checkpoints": "all saved" if a.all else "16 sampled",
               "kept": [r["kept"] for r in rows], "known_logged_heldout_max_abs_err": err}
        write_record(OUT / (f"{run}.all.json" if a.all else f"{run}.json"), rec, require=["kept"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
