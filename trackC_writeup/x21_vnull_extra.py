"""`/challenge-pr` round 3 on #488, finding 1: are X20g's gate nulls (3 of 5 "lower" on V) chance or a defect?

The null draws and the controls come from one procedure (`c10_u4.run_arm`), differing only in their seed key, so they
are exchangeable and a null reads "lower" about once in 21. 3 of 5 has P ≈ 0.005 under that. This draws **20 more
damage-matched draws** of the members-zero arm at step 1000 under a third key ("x21-vnull-extra", prefix "extra"),
with the same code path (the arm itself re-runs first: its V 52 and G are known answers from X20g's gate).

**Rule, fixed before output (12-18 10:05):**
  (i)  the 20 extra draws labelled on V against the gate's 20 controls: false labels f_i;
  (ii) the gate's 5 nulls labelled on V against all 40 controls (gate + extra): "lower" count n_ii.
  **"chance"** if n_ii ≤ 1 (a wider control set absorbs the nulls); **"suspect the null path"** if f_i ≤ 3 and
  n_ii ≥ 3 (fresh draws behave like controls, the nulls still do not); **"unclear"** otherwise.
Beside: the base's V against all 40 (a do-nothing edit). Description; GPU, alone on the card.

    METS_REPO=$PWD METS_DATA=<main>/data HF_HOME=<main>/data/hf python -m trackC_writeup.x21_vnull_extra
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from trackC_writeup import c10_u1 as u1
from trackC_writeup import c10_u4 as u4
from trackC_writeup import x20d, x21g

OUT = u1.DATA / "trackC" / "x21" / "2026-12-18-vnull"
GATE = u1.DATA / "trackC" / "x21" / "2026-12-18-g" / f"gate_{x21g.GATE_STEP}.json"
N_EXTRA = 20


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def verdict(f_i: int, n_ii: int) -> str:
    if n_ii <= 1:
        return "chance"
    if f_i <= 3 and n_ii >= 3:
        return "suspect the null path"
    return "unclear"


def main() -> int:
    from trackS_subspace import s2
    from trackS_subspace.s2 import label
    path = OUT / f"extra_{x21g.GATE_STEP}.json"
    OUT.mkdir(parents=True, exist_ok=True)
    x21g._patch_s2()
    x20d.code_sha = code_sha
    rec, model, heads, inp, hook, ps = x20d._open_step(x21g.GATE_STEP, path)
    try:
        base = heads.cores("base")[0]
        nll_base = u4._nll(rec["configs"]["base"])
        edits, spans = u4.members_zero(heads)
        u4.run_arm("z", edits, spans, x21g.GATE_STEP, ps, rec, model, inp, hook, heads, base, nll_base,
                   "x21-vnull-extra", prefix="extra", n=N_EXTRA)
        s2._save(path, rec)
    finally:
        hook.close()
    g = json.loads(GATE.read_text())
    gc, gm = g["configs"], g["match"]["z"]
    c, m = rec["configs"], rec["match"]["z"]
    ctl = [gc[f"z_ctl_{d}"]["V"] for d in range(u4.N_CTL) if gm["ctl"][str(d)]["matched"]]
    nul = [gc[f"z_null_{d}"]["V"] for d in range(u4.N_NULL) if gm["null"][str(d)]["matched"]]
    ext = [c[f"z_extra_{d}"]["V"] for d in range(N_EXTRA) if m["extra"][str(d)]["matched"]]
    lab_i = [label(v, ctl) for v in ext]
    f_i = sum(x != "as its controls" for x in lab_i)
    lab_ii = [label(v, ctl + ext) for v in nul]
    n_ii = lab_ii.count("lower")
    known = {"z_V": c["z"]["V"], "gate_z_V": gc["z"]["V"], "z_G": c["z"]["G"], "gate_z_G": gc["z"]["G"],
             "base_V": c["base"]["V"], "gate_base_V": gc["base"]["V"]}
    res = {"code": code_sha(), "gate_record": str(GATE), "extra_V": ext, "ctl_V": ctl, "null_V": nul,
           "labels_i": lab_i, "f_i": f_i, "labels_ii": lab_ii, "n_ii": n_ii, "verdict": verdict(f_i, n_ii),
           "base_vs_40": label(c["base"]["V"], ctl + ext), "known": known,
           "known_pass": known["z_V"] == known["gate_z_V"] and known["base_V"] == known["gate_base_V"]}
    from core.records import write_record
    write_record(OUT / "vnull_extra.json", res, require=["extra_V"])
    print(json.dumps({k: res[k] for k in ("extra_V", "f_i", "labels_ii", "n_ii", "verdict", "base_vs_40", "known",
                                          "known_pass")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
