"""B7′ (c″): (c′)'s per-class position null with each stratum split by position in the sequence
(`trackB_circuit/design-B7pcpp.md`; ROADMAP §7 B7′ (c″), carried at (c′)'s close, #463 finding 2).

(c′) (`b7pcp_position.py`) computes a pair's positional chance E_r within its stratum (cell, head,
prompt), with no position bin, so a head whose offset profile changes along the sequence is not
controlled. Here each stratum is split in two at **its prompt's median query position** (over the
persistent rows with i ≥ 16 at that step, every class; a function of i only, never of o or o′), and
everything else is (c′)'s, unchanged: E_r, separability, GP-N / GP-E / GP-R, readings and summaries.

How: ``rows_for_split`` replaces (c′)'s ``rows_for`` (row order unchanged, so (c′)'s ``o2_for_gate``
stays aligned), and ``code_sha`` hashes both files; both are set on (c′)'s module for the duration of
one command (``_patched``), so (c′)'s gate and read run on the split strata under this file's hash.
(c′)'s module is not edited (its hash is in (c′)'s records).

``compare`` reads (c′)'s read and this read and applies R_c″ (design "The rule"), fixed before any
split output.

Re-run (from a worktree, ``METS_DATA=<main tree>/data``):
    python -m trackB_circuit.b7pcpp_split gate --rows <b7pc rows> --out <dir>
    python -m trackB_circuit.b7pcpp_split read --rows <b7pc rows> --gate <dir>/gate.json --out <dir2>
    python -m trackB_circuit.b7pcpp_split compare --cp <c′ read.json> --split <dir2>/read.json --out <dir2>
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from core.records import write_record
from trackB_circuit import b7pcp_position as bp

SURVIVES = "self's excess survives a split by position in the sequence"
POSITIONAL = "self's excess is accounted for by position within the sequence"
MIXED = "self's excess under the split is mixed"
REFUSED = "refused by its gate"
#: (c′)'s read after #462's review (`status-B.md` "B7′ (c′) unit 1"; main tree `data/`)
CP_READ = "b7pcp/2026-12-05-read-r2/read.json"
KEYS = ("reading", "X", "X_ci", "K", "C", "rows", "not_separable_rows")


class B7pcppError(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in (Path(__file__), Path(bp.__file__)):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def split_strata(i: np.ndarray, q: np.ndarray, inv: np.ndarray, q_of: np.ndarray) -> Dict:
    """Each (l, h, q) stratum split at its prompt's median i: half 0 below, 1 at or above."""
    med = {int(p): float(np.median(i[q == p])) for p in np.unique(q)}
    half = (i >= np.array([med[int(p)] for p in q])).astype(np.int64)
    u, inv2 = np.unique(inv.astype(np.int64) * 2 + half, return_inverse=True)
    return {"inv": inv2, "S": int(u.size), "q_of": q_of[u // 2], "half": half, "median_i": med}


def rows_for_split(rows_dir: Path, step: int, labels: bool) -> Dict:
    R = _ORIG["rows_for"](rows_dir, step, labels)
    sp = split_strata(R["i"], R["q"], R["inv"], R["q_of"])
    R.update(inv=sp["inv"], S=sp["S"], q_of=sp["q_of"], half=sp["half"])
    return R


_ORIG = {"rows_for": bp.rows_for, "code_sha": bp.code_sha}


@contextlib.contextmanager
def _patched():
    bp.rows_for, bp.code_sha = rows_for_split, code_sha
    try:
        yield
    finally:
        bp.rows_for, bp.code_sha = _ORIG["rows_for"], _ORIG["code_sha"]


def r_cpp(gate_pass: bool, self_all: str) -> str:
    if not gate_pass:
        return REFUSED
    if self_all.startswith("beyond position"):
        return SURVIVES
    if self_all.startswith("not beyond position"):
        return POSITIONAL
    return MIXED


def cmd_compare(a) -> int:
    cp = json.loads(Path(a.cp).read_text())
    sp = json.loads(Path(a.split).read_text())
    gate = json.loads(Path(sp["gate"]).read_text())
    if sp.get("code") != code_sha() or gate.get("code") != code_sha():
        raise B7pcppError("the split read or its gate was made under other code")
    if cp.get("code") != _ORIG["code_sha"]():
        raise B7pcppError(f"(c′)'s read was made under code {cp.get('code')}, (c′)'s module is {_ORIG['code_sha']()}")
    rows = []
    for a_st, b_st in zip(cp["steps"], sp["steps"]):
        if a_st["step"] != b_st["step"]:
            raise B7pcppError("steps out of order")
        for name in bp.FAMILY:
            ra = [r for r in a_st["readings"] if r["class"] == name][0]
            rb = [r for r in b_st["readings"] if r["class"] == name][0]
            rows.append({"step": a_st["step"], "class": name, "cp": {k: ra.get(k) for k in KEYS},
                         "split": {k: rb.get(k) for k in KEYS}})
    label = r_cpp(bool(gate.get("pass")), sp["summary"]["self"]["all"])
    rec = {"code": code_sha(), "cp_read": str(a.cp), "split_read": str(a.split), "R_cpp": label,
           "summary_cp": cp["summary"], "summary_split": sp["summary"], "rows": rows,
           "separable_cp": cp["separable_per_step"], "separable_split": sp["separable_per_step"]}
    write_record(Path(a.out) / "compare.json", rec, require=("rows",))
    print(json.dumps({"R_cpp": label, "self": sp["summary"]["self"], "prev": sp["summary"]["prev"]}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--rows", required=True)
    g.add_argument("--out", required=True)
    d = sub.add_parser("read")
    d.add_argument("--rows", required=True)
    d.add_argument("--gate", required=True)
    d.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--cp", required=True)
    c.add_argument("--split", required=True)
    c.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        return cmd_compare(a)
    with _patched():
        return {"gate": bp.cmd_gate, "read": bp.cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
