"""B7′ unit 2's tables from the read's step records (`b7p_sink read`), written before any record
was opened (`design-B7p.md` "Unit 1c", "Order"): the grid of descriptions, the per-step counts,
each prompt's sink set, the B7 → B7′ transition table (all cells, and mid-depth apart), and the
beside columns, with unit 1c's arms and `mid_keys` beside where given.

Codes as B7's status: · not read, X positional not separable, R rerouting, L depth-local
persistence, F frozen across depth, P persistent less than at distant layers, ² two-cycle candidate.
"The five" are the v1 prompts other than B7's two newline prompts (`BESIDE5`); their pool is
`b7p_arms.pools` (P exact, N0 joint-weighted).

Tier 1: exploratory, unregistered.
    python -m trackB_circuit.b7p_report <read dir> [--arms arms.json] [--mid-keys mid_keys.json] [--out report.json]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from trackA_force.a1a import V1
from trackB_circuit import b7p_arms as ba
from trackB_circuit import b7p_sink as bp
from trackB_circuit.b2a import STEPS
from trackB_circuit.b7_activity import DESCRIPTIONS, B7Error

CODE = dict(zip(DESCRIPTIONS, ("·", "X", "R", "L", "F", "P")))
HEAVY = [p in bp.BESIDE5["prompts"] for p in V1]
R_FIVE = 0.03               # unit 1c (status-B "B7′ unit 1c", item 1, G16v): an R cell whose five persist ≥ this is "not resolved"
L_BANDS = (0.0214, 0.1731)  # unit 1c (status-B "B7′ unit 1c", item 5, as revised after #455 finding 3): the max
                            # P − N1 over every persistence (L or F) cell of G17 / G17n and of G16f


def r_unresolved(c: Dict, pl: Dict) -> Optional[bool]:
    """An R cell whose five persist ≥ R_FIVE; None (not judged) for a non-R cell or when the five's
    P − N0 is missing or not finite (#456's `/challenge-pr`, finding 5)."""
    if c["description"] != DESCRIPTIONS[2]:
        return None
    v = (pl.get("light") or {}).get("P_minus_N0")
    return None if v is None or not np.isfinite(v) else bool(v >= R_FIVE)


def l_band(c: Dict) -> Optional[str]:
    """An L cell's P − N1 against unit 1c's arms: reachable by a kept sub-R2 key over frozen content,
    by diluted frozen content, or by no arm. Beside only."""
    if c["description"] != DESCRIPTIONS[3] or c.get("N1") is None:
        return None
    d = c["P"] - c["N1"]
    return "sub_key" if d <= L_BANDS[0] else "diluted_frozen" if d <= L_BANDS[1] else "beyond_arms"


def load(read: Path, steps: Sequence[int] = STEPS) -> Dict[int, Dict]:
    recs = {}
    for s in steps:
        f = Path(read) / f"step{s}.json"
        if not f.exists():
            raise B7Error(f"missing {f}")
        r = json.loads(f.read_text())
        if r.get("code") != ba.SINK_CODE or len(r.get("cells", [])) != 23 or not r.get("sha256"):
            raise B7Error(f"{f}: code {r.get('code')}, {len(r.get('cells', []))} cells")
        recs[s] = r
    return recs


def code(c: Dict) -> str:
    return CODE[c["description"]] + ("²" if c.get("two_cycle") else "")


def grid(recs: Dict[int, Dict], key: str = "description") -> Dict:
    """Rows l → l + 1, columns steps; steps where every cell is · are listed apart."""
    steps = sorted(recs)
    empty = [s for s in steps if all(c["description"] == DESCRIPTIONS[0] for c in recs[s]["cells"])]
    cols = [s for s in steps if s not in empty]
    rows = {}
    for l in range(23):
        if key == "description":
            seq = tuple(code(recs[s]["cells"][l]) for s in cols)
        else:
            seq = tuple(CODE[recs[s]["cells"][l]["b7_description"]] for s in cols)
        rows.setdefault(seq, []).append(l)
    return {"empty_steps": empty, "steps": cols, "rows": [{"l": ls, "codes": list(seq)} for seq, ls in rows.items()]}


def counts(recs: Dict[int, Dict]) -> List[Dict]:
    out = []
    for s in sorted(recs):
        cs = recs[s]["cells"]
        d = Counter(CODE[c["description"]] for c in cs)
        mid = [c for c in cs if c["l"] in bp.MIDDLE]
        kept = [c["rows_kept_of_b7"] for c in mid if c.get("rows_kept_of_b7") is not None and "P" in c]
        out.append({"step": s, "read": 23 - d["·"], **{k: d[k] for k in "XRLFP"},
                    "mid": dict(Counter(CODE[c["description"]] for c in mid)),
                    "mid_rows_kept_of_b7_median": float(np.median(kept)) if kept else None,
                    "two_cycle": sum(bool(c.get("two_cycle")) for c in cs),
                    "n0k_flags": sum(bool(c.get("n0k_flag")) for c in cs),
                    "beside_frac_changed": recs[s].get("beside_frac_changed"),
                    "beside_frozen_rule_changes": len(recs[s].get("beside_frozen_rule_changes", []))})
    return out


def transitions(recs: Dict[int, Dict]) -> Dict:
    """B7's description against B7′'s per cell, counted; mid-depth (7 → 8 … 19 → 20) apart."""
    allc, mid = Counter(), Counter()
    for r in recs.values():
        for c in r["cells"]:
            k = f"{CODE[c['b7_description']]}→{CODE[c['description']]}"
            allc[k] += 1
            if c["l"] in bp.MIDDLE:
                mid[k] += 1
    return {"all": dict(sorted(allc.items())), "mid": dict(sorted(mid.items()))}


def sinks(recs: Dict[int, Dict]) -> Dict:
    out = {}
    for s in sorted(recs):
        out[s] = {p: {"keys": [(k["key"], k["token"]) for k in v["keys"]],
                      "first_newline": [k["key"] for k in v["keys"] if k["first_newline"]],
                      "first_dot": [k["key"] for k in v["keys"] if k["first_dot"]],
                      "floored": len(v["floored"]), "unconverged": bool(v["unconverged"]),
                      "near_miss_heads": v["near_miss"]["heads_in_band"],
                      "frozen_rule_added": v["beside_frozen_rule"]["added"]}
                  for p, v in recs[s]["sinks"].items()}
    return out


def five(recs: Dict[int, Dict]) -> List[Dict]:
    """Per read mid cell: the five's and the heavy two's pooled P − N0, the equal-weight P beside."""
    out = []
    for s in sorted(recs):
        for c in recs[s]["cells"]:
            if c["l"] in bp.MIDDLE and "P" in c and "per_prompt" in c:
                pl = ba.pools(c, HEAVY)
                out.append({"step": s, "l": c["l"], "code": code(c), "b7": CODE[c["b7_description"]],
                            "P": c["P"], "N0": c["N0"], "P_eq": c.get("P_eq"), "P_eq_ci": c.get("P_eq_ci"),
                            "five_P_minus_N0": pl["light"]["P_minus_N0"] if pl["light"] else None,
                            "heavy_P_minus_N0": pl["heavy"]["P_minus_N0"] if pl["heavy"] else None,
                            "five_joint_share": pl["light_joint_share"],
                            "prompts_with_joint_rows": c.get("prompts_with_joint_rows"),
                            "P_minus_N1": None if c.get("N1") is None else c["P"] - c["N1"], "L_band": l_band(c),
                            "R_unresolved": r_unresolved(c, pl)})
    return out


def report(read: Path, arms: Optional[Path] = None, mid_keys: Optional[Path] = None) -> Dict:
    recs = load(read)
    rec = {"read": str(read), "code": ba.SINK_CODE, "sha256_files": len(next(iter(recs.values()))["sha256"]),
           "grid": grid(recs), "grid_b7": grid(recs, "b7"), "counts": counts(recs),
           "transitions": transitions(recs), "sinks": sinks(recs), "five": five(recs)}
    if arms:
        a = json.loads(Path(arms).read_text())
        rec["arms"] = {k: v["summary"] for k, v in a["arms"].items()}
        rec["arms_meta"] = {k: a["meta"].get(k) for k in ("code", "sink_code", "start", "end", "seeds_run")}
    if mid_keys:
        m = json.loads(Path(mid_keys).read_text())
        rec["mid_keys"] = {s: {"released": {p: v["released"] for p, v in x["sets"].items() if v["released"]},
                               "mid_changes": x["mid_changes"], "changes": x["changes"]}
                           for s, x in m["steps"].items()}
    return rec


def show(rec: Dict) -> str:
    g = rec["grid"]
    lines = [f"empty steps: {g['empty_steps']}", "| l → l + 1 | " + " | ".join(map(str, g["steps"])) + " |",
             "|---" * (len(g["steps"]) + 1) + "|"]
    for r in g["rows"]:
        lines.append(f"| {', '.join(map(str, r['l']))} | " + " | ".join(r["codes"]) + " |")
    lines.append("")
    lines.append("| step | read | X | R | L | F | P | mid | mid rows kept of B7 | ² | N0k flags | frac ⅛/½ changed | frozen-rule changes |")
    lines.append("|---" * 13 + "|")
    for c in rec["counts"]:
        fr = c["beside_frac_changed"] or {}
        lines.append(f"| {c['step']} | {c['read']} | {c['X']} | {c['R']} | {c['L']} | {c['F']} | {c['P']} | "
                     f"{' '.join(f'{k}{v}' for k, v in sorted(c['mid'].items()))} | "
                     f"{'' if c['mid_rows_kept_of_b7_median'] is None else round(c['mid_rows_kept_of_b7_median'], 2)} | "
                     f"{c['two_cycle']} | {c['n0k_flags']} | {fr.get('0.125')}/{fr.get('0.5')} | {c['beside_frozen_rule_changes']} |")
    lines += ["", f"transitions, all: {rec['transitions']['all']}", f"transitions, mid: {rec['transitions']['mid']}"]
    f = rec["five"]
    lines.append(f"L cells by P − N1 band (unit 1c): {dict(Counter(x['L_band'] for x in f if x['L_band']))}")
    lines.append(f"R mid cells not resolved (five's P − N0 ≥ {R_FIVE}): {sum(x['R_unresolved'] is True for x in f)} "
                 f"of {sum(x['code'].startswith('R') for x in f)}, not judged {sum(x['code'].startswith('R') and x['R_unresolved'] is None for x in f)}")
    for code_ in "RLF":
        v = [x["five_P_minus_N0"] for x in f if x["code"].startswith(code_) and x["five_P_minus_N0"] is not None]
        if v:
            lines.append(f"mid {code_} cells: {len(v)}; five's P − N0 10/50/90 % "
                         f"{np.round(np.quantile(v, [0.1, 0.5, 0.9]), 3).tolist()}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("read")
    ap.add_argument("--arms")
    ap.add_argument("--mid-keys")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rec = report(Path(a.read), a.arms, a.mid_keys)
    if a.out:
        Path(a.out).write_text(json.dumps(rec, indent=1, default=str))  # json-writer: a derived table, not a record
    print(show(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
