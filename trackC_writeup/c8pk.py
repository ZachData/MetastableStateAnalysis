"""
trackC_writeup/c8pk.py — C8′ (k): the read without rule T's span cutoff (`design-C8pk.md`; rules and labels
in `c8pk_rules.py`). No GPU: it reads C4's records already saved for B_K↑, BKD, BKM, BKX, BKL and B_K.

``python -m trackC_writeup.c8pk read --out "$METS_DATA/trackC/c8p/$(date +%F)-k"``

Before the statistic, in order (each refuses on a miss):
1. every arm's records are the ones an earlier reading fingerprinted (B_K has none on record: its
   sha256 is taken here and written to ``reading.json``);
2. **known answer 1**: per arm and gated τ, the per-prompt violation matrices summed over prompts equal
   ``c4_close.per_transition`` (rule T's matrices) on every state read;
3. **known answer 2**: BKX's per-state "top" (the most prompts on one transition outside {T1, T2}) on
   its 21 states equals (j)'s ``reading.json`` ``per_tau_F`` beside, at every gated τ.
Then S per arm, prompt and τ, the pairs, the controls, R_k and R_l → ``reading.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from trackA_force.a1a import DATA, REPO, V1
from trackC_writeup import c4_close as cc
from trackC_writeup import c4_read as cr
from trackC_writeup import c4_train as ct
from trackC_writeup import c4pdf_read as pr
from trackC_writeup import c4pdf_rules as rl
from trackC_writeup import c8_read as c8r
from trackC_writeup import c8pk_rules as rk

U3 = DATA / "trackC/c8/2026-11-29-u3"
H = DATA / "trackC/c8p/2026-11-30-h"
J = DATA / "trackC/c8p/2026-11-30-j"
U1F = DATA / "trackC/c8p/2026-11-30-u1f"
K3B = DATA / "trackC/c4pdf/2026-11-24-u3b"
#: arm → (records root, the reading that fingerprinted them, its key under "inputs")
SOURCES = {"BKup": (U3 / "records_root", U3 / "reading_fw128.json", "BKup_records"),
           "BKD": (H / "records_root", H / "reading.json", "BKD_records"),
           "BKM": (H / "records_root", H / "reading.json", "BKM_records"),
           "BKX": (J / "records_root", J / "reading.json", "records"),
           "BKL": (U1F / "records_root", U1F / "reading_late.json", "BKL_records"),
           "BK": (K3B, None, None)}


class C8pkRefused(RuntimeError):
    pass


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pk.py").read_bytes()).hexdigest()[:12]


def saved_states(root: Path, arm: str) -> list:
    return sorted({int(f.name.split("_")[0][4:]) for f in (root / arm / "records").glob("step*_*.json")})


def check_sources() -> dict:
    out = {}
    for arm, (root, reading, key) in SOURCES.items():
        st = saved_states(root, arm)
        sha = c8r._records_sha(root, arm, st)
        row = {"dir": str(root / arm), "states": [st[0], st[-1], len(st)], "sha256": sha}
        if reading is not None:
            want = json.loads(reading.read_text())["inputs"][key]
            if want["states"] != row["states"] or want["sha256"] != sha:
                raise C8pkRefused(f"{arm}: records differ from {reading.name}'s fingerprint")
            row["checked_against"] = {"file": str(reading), "sha256": _sha(reading)}
        else:
            row["checked_against"] = None                 # B_K: beside only, fingerprinted here
        missing = [s for s in rk.states(arm, rk.ALL_OFFSETS) if s not in st]
        if missing:
            raise C8pkRefused(f"{arm}: no records at {missing}")
        out[arm] = row
    return out


def per_prompt(recs, key: str, steps: Sequence[int]) -> Dict[str, np.ndarray]:
    """prompt → (steps, transitions) 0/1, by `c4_close.per_transition`'s rule, one prompt at a time."""
    from core.metrics import energy_violation_severity
    field, tol = ("e1", cc.REL_TOL) if key == "u" else ("e1c", float(key))
    n = len(recs[(steps[0], V1[0])][field]) - 1
    out = {}
    for p in V1:
        m = np.zeros((len(steps), n), int)
        for i, s in enumerate(steps):
            for layer in energy_violation_severity(list(recs[(s, p)][field]), rel_tol=tol)["violation_layers"]:
                m[i, layer - 1] = 1
        out[p] = m
    return out


def _top(mat: np.ndarray) -> list:
    return [int(max((r[t] for t in range(len(r)) if t not in rl.END_SET), default=0)) for r in mat]


def known_answers(recs_of, taus) -> dict:
    for arm, recs in recs_of.items():
        st = list(rk.states(arm, rk.ALL_OFFSETS))
        for k in taus:
            summed = sum(per_prompt(recs, k, st).values())
            if not np.array_equal(summed, cc.per_transition(recs, k, st)):
                raise C8pkRefused(f"known answer 1: {arm} at {k}")
    fs = saved_states(SOURCES["BKX"][0], "BKX")
    recs = pr.load_recs(SOURCES["BKX"][0], "BKX", fs)
    jr = json.loads((J / "reading.json").read_text())
    for k in taus:
        mine = _top(sum(per_prompt(recs, k, fs).values()))
        theirs = [jr["per_tau_F"][k]["beside"]["top"][str(s)] for s in fs]
        if mine != theirs:
            raise C8pkRefused(f"known answer 2: BKX's top at {k}: {mine} vs {theirs}")
    return {"KA1": "per-prompt sums equal rule T's matrices on every arm, state and gated τ",
            "KA2": f"BKX's top on {len(fs)} states equals (j)'s reading at every gated τ"}


def read(a) -> int:
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    taus = list(pr.gated_arms())
    src = check_sources()
    recs_of = {arm: pr.load_recs(SOURCES[arm][0], arm, rk.states(arm, rk.ALL_OFFSETS)) for arm in SOURCES}
    ka = known_answers(recs_of, taus)
    S, S_all, S_any, idx = {}, {}, {}, [rk.ALL_OFFSETS.index(o) for o in rk.POST_OFFSETS]
    for arm, recs in recs_of.items():
        st = list(rk.states(arm, rk.ALL_OFFSETS))
        S[arm], S_all[arm], S_any[arm] = {}, {}, {}
        for k in taus:
            pp = per_prompt(recs, k, st)
            post = {p: m[idx] for p, m in pp.items()}
            S[arm][k] = rk.stat(post, V1).tolist()
            S_all[arm][k] = rk.stat(pp, V1).tolist()
            S_any[arm][k] = rk.states_any(post, V1).tolist()
    res = rk.read(S, taus)
    beside_all = rk.read(S_all, taus)
    rec = {"design": "trackC_writeup/design-C8pk.md", "tier": 1,
           "rules": {"c8pk_rules": rk.code_sha(), "c4pdf_rules": rl.code_sha()}, "code": code_sha(),
           "gated": taus, "prompts": list(V1), "offsets": list(rk.POST_OFFSETS), "alpha": rk.ALPHA,
           "inputs": src, "known_answers": ka,
           "S": S, **res,
           "beside_unread": {"S_all_offsets": S_all, "states_any": S_any,
                             "all_offsets_pairs": {k: v["label"] for k, v in beside_all["pairs"].items()},
                             "all_offsets_R_k": beside_all["R_k"]}}
    ct._jdump(out / "reading.json", rec)
    print(json.dumps({"controls": {k: v["pass"] for k, v in res["controls"].items()},
                      "pairs": {k: v["label"] for k, v in res["pairs"].items()},
                      "R_k": res["R_k"], "R_l": res["R_l"]}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8pk")
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("read")
    q.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
