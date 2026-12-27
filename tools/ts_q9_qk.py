"""tools/ts_q9_qk.py — ``MATH_TRAINING_SYMMETRY.md`` §19: §14's toy with W_Q, W_K rescaled, alone and with W_V, W_O.
It imports §14's toy and changes nothing in it, so §14's records stay loadable. CPU.

    python -m tools.ts_q9_qk run  [--out DIR]     # resumes per run; the known answer first
    python -m tools.ts_q9_qk read [--out DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from tools import ts_q9_toy as q9  # noqa: E402

OUT = HERE / "data" / "ts" / "q9" / "2026-12-27-qk"
BETAS = (0.25, 4.0)
CONDS = ("qk", "both")
OPTS = ("sgd", "adam")
BASE_CODE = "25f07a4510ec"          # §14's records; the toy file must still be the one that made them


class QKError(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def train(seed: int, alpha: float, beta: float, opt: str, lr: float, max_steps: int = q9.MAX_STEPS) -> Dict:
    """§14's ``train`` from an init whose QK pair is rescaled too (the function at step 0 is unchanged)."""
    import torch
    base = q9.init

    def rescaled(s, a):
        p = base(s, a)
        with torch.no_grad():
            for layer in range(q9.L):
                p[f"Q{layer}"] *= beta
                p[f"K{layer}"] /= beta
        return p

    q9.init = rescaled
    try:
        return q9.train(seed, alpha, opt, lr, max_steps)
    finally:
        q9.init = base


def conditions() -> List[tuple]:
    """(name, seed, alpha, beta, opt)."""
    return [(f"{o}|{c}{b}|s{s}", s, b if c == "both" else 1.0, b, o)
            for o in OPTS for c in CONDS for b in BETAS for s in q9.SEEDS]


def base_record(name: str) -> Dict:
    p = q9.OUT / (name.replace("|", "_") + ".json")
    rec = json.loads(p.read_text())
    if rec["code"] != BASE_CODE or q9.code_sha() != BASE_CODE:
        raise QKError(f"{p}: §14's records and toy must both be {BASE_CODE} (record {rec['code']}, toy {q9.code_sha()})")
    return rec


def known_answer(out: Path) -> Dict:
    """The wrapper at β = 1 on one of §14's rescaled runs: the same onset, within one check."""
    from core.records import write_record
    p = out / "known.json"
    if p.exists() and json.loads(p.read_text())["code"] == code_sha():
        rec = json.loads(p.read_text())
        if not rec["pass"]:                                   # a failed gate stays failed on the next start
            raise QKError(f"{p}: the known answer failed with this code: {rec['onsets']}")
        return rec
    then = base_record("sgd|a4.0|s0")["onset"]
    now = train(0, 4.0, 1.0, "sgd", q9.LR["sgd"])["onset"]
    rec = {"code": code_sha(), "onsets": [then, now], "pass": now is not None and abs(now - then) <= q9.EVERY}
    write_record(p, rec, require=["onsets"],
                 allow_constant={"onsets": "the known answer is the two onsets being equal"})
    if not rec["pass"]:
        raise QKError(f"known answer: §14 recorded onset {then}, the wrapper gives {now}")
    print(f"known answer: §14 {then}, wrapper {now}", flush=True)
    return rec


def run(out: Path) -> None:
    from core.records import write_record
    out.mkdir(parents=True, exist_ok=True)
    known_answer(out)
    for name, seed, alpha, beta, opt in conditions():
        p = out / (name.replace("|", "_") + ".json")
        if p.exists():
            if json.loads(p.read_text())["code"] != code_sha():
                raise QKError(f"{p} was made by other code")
            continue
        r = train(seed, alpha, beta, opt, q9.LR[opt])
        rec = {"name": name, "code": code_sha(), "seed": seed, "alpha": alpha, "beta": beta, "opt": opt, **r}
        rec["losses"] = [c["loss"] for c in rec["curve"]]
        write_record(p, rec, require=["losses"])
        print(f"{name}: onset {r['onset']} [{r['seconds']}s]", flush=True)


def delta_at_onset(rec: Dict) -> Optional[float]:
    if rec["onset"] is None:
        return None
    c = next(c for c in rec["curve"] if c["step"] == rec["onset"])
    return max(c["delta_ov"], c["delta_qk"])


def split_word(qk: Sequence[Optional[int]], ov: Sequence[Optional[int]]) -> str:
    w = q9.compare(qk, ov)["word"]
    return {"faster": "QK's parametrisation moves onset more", "slower": "QK's parametrisation moves onset less",
            "not shown": "not separated"}[w]


def read(out: Path) -> Dict:
    from core.records import write_record
    recs = {}
    for name, *_ in conditions():
        rec = json.loads((out / (name.replace("|", "_") + ".json")).read_text())
        if rec["code"] != code_sha():
            raise QKError(f"{name} was made by other code")
        recs[name] = rec
    res: Dict = {"design": "MATH_TRAINING_SYMMETRY.md §19", "code": code_sha(), "base_code": BASE_CODE, "opt": {}}
    ratios = []
    for o in OPTS:
        base = [base_record(f"{o}|a1.0|s{s}")["onset"] for s in q9.SEEDS]
        cell = {}
        for b in BETAS:
            ov = [base_record(f"{o}|a{b}|s{s}")["onset"] for s in q9.SEEDS]
            for c in CONDS:
                rows = [recs[f"{o}|{c}{b}|s{s}"] for s in q9.SEEDS]
                got = q9.compare([r["onset"] for r in rows], base)
                deltas = [d for d in map(delta_at_onset, rows) if d is not None]
                got["delta_at_onset"] = float(np.median(deltas)) if deltas else None
                got["gradient_flow"] = bool(o != "sgd" or (deltas and got["delta_at_onset"] <= q9.CHECK_AT))
                cell[f"{c}{b}"] = got
                ratios.append(got["median_ratio"])
            ov_got = q9.compare(ov, base)
            cell[f"ov{b}"] = {k: ov_got[k] for k in ("word", "median_ratio", "onsets")}
            cell[f"split{b}"] = split_word(cell[f"qk{b}"]["onsets"], ov_got["onsets"])
        res["opt"][o] = cell
    res["ratios"] = ratios
    write_record(out / "reading.json", res, require=["ratios"])
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    import torch
    torch.set_num_threads(3)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.out)
        return 0
    res = read(a.out)
    for o, cell in res["opt"].items():
        for k, v in cell.items():
            print(o, k, v if isinstance(v, str) else (v["word"], round(v["median_ratio"], 2), v["onsets"],
                                                      v.get("delta_at_onset"), v.get("gradient_flow")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
