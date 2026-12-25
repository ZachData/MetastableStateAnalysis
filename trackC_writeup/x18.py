"""
trackC_writeup/x18.py — X18, the joint timeline after A3 (`design-X18.md`, frozen by Claude, delegated, 2026-12-21).
No forward pass: A3's located rows re-derived from A3's stored series (K1), and every later finding drawn as a band
whose quoted numbers are re-derived from its own record (K2; a band that does not re-derive is drawn "doc only").

    METS_DATA=<main>/data python -m trackC_writeup.x18 build     # CPU; writes data/trackC/x18/2026-12-21/timeline.json
    METS_DATA=<main>/data python -m trackC_writeup.x18 page      # the page's two files from timeline.json

Tier 1, unregistered, description.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from trackC_writeup import c10_u1 as u1

DATA = u1.DATA
OUT = DATA / "trackC" / "x18" / "2026-12-21"
A3_ROWS = DATA / "trackA" / "a3" / "2026-10-20-A3u5b" / "a3_rows.json"
B1 = Path("/run/media/system/HDD_1TB/mets_data/trackB_b1/2026-10-14b/b1.json")
M1U = DATA / "trackC" / "c5m1u" / "2026-12-13" / "results.json"
C10U1 = DATA / "trackC" / "c10" / "2026-12-10-u1" / "read.json"
X19H = DATA / "trackC" / "x19h" / "2026-12-19" / "reading.json"
X19G2 = DATA / "trackC" / "x19g2" / "2026-12-19" / "reading.json"
X19G = DATA / "trackC" / "x19" / "2026-12-16-g" / "readings.json"
U4 = DATA / "trackC" / "c10" / "2026-12-15-u4" / "readings.json"
LOCATED = ("E5", "E6u", "E6b", "E1", "E2", "E8", "E3", "E4", "E10", "E7")
TOL = 1e-3                           # placed: a quoted number re-derives when it matches to its quoted precision


class X18Error(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- K1: A3's located rows

def relocate(row: Dict) -> Optional[int]:
    """A3's step for one stored row, recomputed with A3's own locator on its stored series and σ."""
    from trackA_force import a3
    x = np.asarray(row["series"], float)
    if row.get("located_by") == "design-A5 D4 (a)":
        return a3.d4a(x)["step"]
    if row.get("located_by") == "§4, no floor":
        return a3.place(x, row["dir"], None, floor=None)["step"]
    kind = "turn" if row["dir"] == "turn" else "half"
    direction = "down" if row["dir"] == "turn" else row["dir"]
    return a3.place(x, direction, row["sigma"], kind)["step"]


def k1() -> Dict:
    rec = json.loads(A3_ROWS.read_text())
    rows = {}
    for rid in LOCATED:
        r = rec["rows"][rid]
        got = relocate(r)
        rows[rid] = {"what": r["row"], "stored": r["step"], "recomputed": got, "pass": got == r["step"],
                     "censored": r.get("censored"), "second": (rec["rows"].get("E8_peak", {}).get("step") if rid == "E8"
                                                               else rec["rows"].get("E6b_full", {}).get("step") if rid == "E6b"
                                                               else None)}
    return {"record": str(A3_ROWS), "sha": _sha(A3_ROWS), "steps": rec["steps"], "rows": rows,
            "pass": all(r["pass"] for r in rows.values())}


# ---------------------------------------------------------------- K2: the bands

def _close(a: float, b: float, tol: float = TOL) -> bool:
    return bool(abs(a - b) <= tol)


def band_m1u() -> Dict:
    """C5 M1u, seed 0: the same-id pairs' last-layer cosine median per step (raw and centred)."""
    c = json.loads(M1U.read_text())["cells"]
    per = {fr: {s: float(v["0"]["final_median"]) for s, v in c[fr].items()} for fr in ("raw", "cen")}
    return {"series": per, "steps": sorted(int(s) for s in per["raw"])}


def band_b1() -> Dict:
    b = json.loads(B1.read_text())
    per = {s: v["reading"] for s, v in b["steps"].items()}
    first_on = min(int(s) for s, v in per.items() if v == "on")
    return {"series": per, "first_on": first_on, "quoted": {"first_on": 512},
            "pass": first_on == 512 and per["0"] == "off" and all(per[s] == "on" for s in ("1000", "2000", "4000", "8000"))}


def band_c10() -> Dict:
    r = json.loads(C10U1.read_text())["rows"]
    runs = [k for k in r if k.startswith("pythia-410m")]
    mins = {k: int(r[k]["s_star"]) for k in runs}
    depth = {k: float(r[k]["d"]) for k in runs}
    m0 = {k: [float(x) for x in r[k]["m"]] for k in runs}
    return {"s_star": mins, "d": depth, "median_e2_seed0": m0["pythia-410m"], "grid": r["pythia-410m"]["grid"],
            "quoted": {"s_star_all": 1000, "d_seed0": 0.500},
            "pass": all(v == 1000 for v in mins.values()) and _close(depth["pythia-410m"], 0.500, 5e-3)}


def band_x19h() -> Dict:
    r = json.loads(X19H.read_text())
    acc = {s: float(v["acc"][0]) for s, v in r["cells"].items()}
    lo = min(acc, key=acc.get)
    return {"series": acc, "min_step": int(lo), "min": acc[lo], "quoted": {"min_step": 1000, "min": 0.42},
            "pass": int(lo) == 1000 and _close(acc[lo], 0.42)}


def band_x19g2() -> Dict:
    r = json.loads(X19G2.read_text())
    dup = {s: float(v["target"]["classes"]["dup"]) for s, v in r["steps"].items()}
    return {"series": dup, "quoted": {"1000": 0.02, "2000": 0.38, "4000": 0.92},
            "pass": _close(dup["1000"], 0.02, 5e-3) and _close(dup["2000"], 0.38, 5e-3) and _close(dup["4000"], 0.92, 5e-3)}


def band_x19g() -> Dict:
    r = json.loads(X19G.read_text())["rows"]
    ex = {s: float(v["excess"]) for s, v in r.items()}
    pk = min(ex, key=ex.get)
    return {"series": ex, "outcome": {s: v["outcome"] for s, v in r.items()}, "peak_step": int(pk), "peak": ex[pk],
            "quoted": {"peak_step": 8000, "peak": -0.029, "gone_by": 16000},
            "pass": int(pk) == 8000 and _close(ex[pk], -0.029, 5e-4) and r["16000"]["outcome"] == "survives"}


def band_u4() -> Dict:
    r = json.loads(U4.read_text())["steps"]
    n = {s: {"flip": len(v["specific"]["t"]), "mirror": len(v["specific"]["m"])} for s, v in r.items() if "specific" in v}
    return {"series": n, "quoted": {"1000": [13, 2], "4000": [9, 4], "143000": [12, 0]},
            "pass": n == {"1000": {"flip": 13, "mirror": 2}, "4000": {"flip": 9, "mirror": 4},
                          "143000": {"flip": 12, "mirror": 0}}}


BANDS: Dict[str, Dict] = {
    "m1u": {"what": "identical tokens part (same-id cosine, last layer; C5 M1u, seed 0)", "fn": band_m1u, "rec": M1U},
    "b1": {"what": "L5H2's previous-token signature on (B1)", "fn": band_b1, "rec": B1},
    "c10": {"what": "the OV turn's bottom on all ten 410m seeds (C10 U1)", "fn": band_c10, "rec": C10U1},
    "x19h": {"what": "IOI accuracy below chance (X19h)", "fn": band_x19h, "rec": X19H},
    "x19g2": {"what": "L7H8 becomes a repeated-bigram head (X19g″, dup share)", "fn": band_x19g2, "rec": X19G2},
    "x19g": {"what": "the four members' specific copying share (X19g)", "fn": band_x19g, "rec": X19G},
    "u4": {"what": "layers whose flip costs copying beyond controls (U4)", "fn": band_u4, "rec": U4},
}


def m1u_pass(b: Dict) -> bool:
    """M1u's quoted: raw cosine near 1 at 128 (no parting), parted by 1000 and 4000 (well below 1)."""
    raw = b["series"]["raw"]
    return bool(raw["128"] > 0.99 and raw["1000"] < 0.9 and raw["4000"] < 0.9)


def build(out: Path) -> Dict:
    from core.records import write_record
    res = {"code": code_sha(), "design": "trackC_writeup/design-X18.md", "K1": k1(), "bands": {}}
    for key, spec in BANDS.items():
        p: Path = spec["rec"]
        if not p.exists():
            res["bands"][key] = {"what": spec["what"], "status": "doc only (record missing)", "record": str(p)}
            continue
        b = spec["fn"]()
        ok = m1u_pass(b) if key == "m1u" else b["pass"]
        res["bands"][key] = {"what": spec["what"], "record": str(p), "sha": _sha(p), **b,
                             "status": "re-derived" if ok else "doc only (does not re-derive)"}
    res["n_rederived"] = sum(v["status"] == "re-derived" for v in res["bands"].values())
    res["k1_steps"] = [r["recomputed"] for r in res["K1"]["rows"].values()]
    write_record(out / "timeline.json", res, require=["k1_steps"])
    return res


# ---------------------------------------------------------------- the page's rows (from timeline.json)

LANES = (  # (id, group, label, marker key) in the figure's order
    ("E5", "located", "effective rank falls (E5)", None), ("E6u", "located", "closest to unigram (E6u, minimum)", None),
    ("E6b", "located", "closest to bigram (E6b, minimum)", None), ("E1", "located", "energy break: violations (E1)", None),
    ("E2", "located", "OV turn: attractive fraction falls (E2)", None), ("E8", "located", "ESD tail α falls (E8)", None),
    ("E3", "located", "induction at +1, L8H6 + L11H14 (E3)", None), ("E4", "located", "L5H2 previous-token (E4)", None),
    ("E10", "located", "LR schedule (E10, the confound)", None), ("E7", "located", "weight change (E7, censored)", None),
    ("b1", "band", "L5H2's signature on (B1's on/off rule; 1 = on; A3's E4 half-point: 1000)", "first_on"), ("m1u", "band", "identical tokens' cosine (C5 M1u, raw)", None),
    ("c10", "band", "OV turn, seed 0's median E2 (C10 U1; 0.0 at 1000 and 2000 on 10 of 10 seeds; first minimum 1000)", "bottom"),
    ("x19h", "band", "IOI accuracy (X19h; chance 0.5)", "min_step"), ("x19g2", "band", "L7H8's repeated-bigram attention share (X19g″)", None),
    ("x19g", "band", "members' specific copying share (X19g; more negative = more; ≈ 0 from 16000)", "peak_step"),
    ("u4", "band", "layers whose flip costs copying beyond controls (U4, of 24)", None),
)


def page_rows(t: Dict) -> Dict:
    """Long rows (lane, step, value) for the page, and one summary row per lane."""
    rows, lanes = [], []
    k1r = t["K1"]["rows"]
    a3 = json.loads(A3_ROWS.read_text())["rows"]
    for order, (lid, group, label, mk) in enumerate(LANES):
        if group == "located":
            ser = dict(zip(t["K1"]["steps"], a3[lid]["series"]))
            mark = k1r[lid]["recomputed"]
            status = "re-derived" if k1r[lid]["pass"] else "doc only"
            rec, sha = t["K1"]["record"], t["K1"]["sha"]
        else:
            b = t["bands"][lid]
            status, rec, sha = b["status"], b["record"], b.get("sha")
            if "series" not in b:                  # a "doc only (record missing)" band: listed, not drawn (#493 challenge)
                lanes.append({"lane": lid, "order": order, "group": group, "label": label, "date": "doc only",
                              "status": status, "record": rec.replace(str(DATA), "data"), "sha256": sha})
                continue
            if lid == "b1":
                ser = {int(s): 1.0 if v == "on" else 0.0 for s, v in b["series"].items()}
            elif lid == "m1u":
                ser = {int(s): v for s, v in b["series"]["raw"].items()}
            elif lid == "c10":
                ser = dict(zip(b["grid"], b["median_e2_seed0"]))
            elif lid == "u4":
                ser = {int(s): float(v["flip"]) for s, v in b["series"].items()}
            else:
                ser = {int(s): float(v) for s, v in b["series"].items()}
            mark = (b.get("first_on") if mk == "first_on" else 1000 if mk == "bottom" else b.get(mk) if mk else None)
        for s in sorted(int(x) for x in ser):
            rows.append({"lane": lid, "order": order, "group": group, "label": label, "step": s,
                         "value": float(ser[s] if s in ser else ser[str(s)]), "marker": bool(mark is not None and s == mark)})
        lanes.append({"lane": lid, "order": order, "group": group, "label": label,
                      "date": (f"{mark}" if mark is not None else "described, no single step"), "status": status,
                      "record": rec.replace(str(DATA), "data"), "sha256": sha})
    return {"rows": rows, "lanes": lanes}


def write_page_files(out: Path) -> None:
    t = json.loads((out / "timeline.json").read_text())
    pr = page_rows(t)
    meta = [{"label": "x18.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
            {"label": "Input", "value": f"timeline.json sha256 {_sha(out / 'timeline.json')}"}]
    (out / "page_series.json").write_text(json.dumps({"rows": pr["rows"], "meta": meta}))  # json-writer: the page's upload, read from timeline.json (a record)
    (out / "page_lanes.json").write_text(json.dumps({"rows": pr["lanes"], "meta": meta}))  # json-writer: the page's upload, read from timeline.json (a record)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=("build", "page"))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if a.cmd == "page":
        write_page_files(a.out)
        return 0
    r = build(a.out)
    print("K1", r["K1"]["pass"], {k: (v["stored"], v["recomputed"]) for k, v in r["K1"]["rows"].items()})
    for k, v in r["bands"].items():
        print(k, v["status"], {kk: v.get(kk) for kk in ("first_on", "min_step", "min", "peak_step", "peak", "s_star")
                               if kk in v})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
