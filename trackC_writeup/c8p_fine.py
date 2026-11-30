"""
trackC_writeup/c8p_fine.py — C8′ U1 as frozen after `/challenge-pr` on #394 (findings 1, 2, 5),
before any BKL record existed. It wraps `c8p` unchanged (its hash, and `c8p_rules`', are in
P-SCH11's entry) and changes three things:

1. **The grid** (finding 2): BKL saves and rule T reads 256 + C4′'s offsets ≤ 128 *and* 288 + the
   same offsets ≤ 96, so its overshoot is seen at +1, +2, +4, … from 288, as B_K↑'s was from 256.
   The first BKL run (256 + offsets only) was stopped at ≈ 340 before any hcheck or record; it is
   not read.
2. **The root is resolved** (finding 1): `Mets_hdd_storage` is a symlink, and `c8p.hcheck` stores
   the resolved arm directory while `c8p.records` stores the root as given, so `read-late` refused
   every record on the default root. Every command here passes the resolved root.
3. **"Too small" is told from "early"** (finding 5): ``SMALL`` = B_K's drift at 272 over B_K↑'s
   (0.11592 / 0.16954 = 0.6837, U3's ``place.json``), the share of B_K↑'s first-16 drift that gave no
   transient at the branch. If R_late reads "early" and BKL's 288 → 304 increment over B_K↑'s
   256 → 272 (``inc_L_over_inc_up``, `hcheck.json`) is below SMALL, the label is
   "early or too small: not told apart".

    python -m trackC_writeup.c8p_fine train            # then hcheck --out, records --out, read-late --out
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List, Optional, Sequence

from trackA_force.a1a import REPO
from trackC_writeup import c4pdf_rules as rl
from trackC_writeup import c8p
from trackC_writeup import c8p_rules as r8p

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/u1f").resolve()
SMALL = 0.11592275275358574 / 0.16954301132694385      # B_K / B_K↑ drift at 272 (U3 place.json)


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8p_fine.py").read_bytes()).hexdigest()[:12]


def fine_states() -> List[int]:
    a = {r8p.BRANCH_FROM + k for k in rl.OFFSETS if r8p.BRANCH_FROM + k <= r8p.LATE_UNTIL}
    b = {r8p.LATE_FROM + k for k in rl.OFFSETS if r8p.LATE_FROM + k <= r8p.LATE_UNTIL}
    return sorted(a | b)


def final_label(r_late: str, ratio: float) -> str:
    if r_late.startswith("early") and ratio < SMALL:
        return "early or too small: not told apart"
    return r_late


_codes = c8p.codes


def _patch() -> None:
    c8p.late_states = fine_states
    c8p.ROOT = ROOT
    c8p.codes = lambda: {**_codes(), "c8p_fine": code_sha()}


def main(argv: Optional[Sequence[str]] = None) -> int:
    import sys
    _patch()
    argv = list(sys.argv[1:] if argv is None else argv)
    rc = c8p.main(argv)
    if argv and argv[0] == "read-late":
        out = Path(argv[argv.index("--out") + 1])
        rd = json.loads((out / "reading_late.json").read_text())
        ratio = json.loads((out / "hcheck.json").read_text())["H-late"]["beside"]["inc_L_over_inc_up"]
        rd.update({"grid": "fine (c8p_fine)", "small": SMALL, "inc_L_over_inc_up": ratio,
                   "R_late_final": final_label(rd["R_late"], ratio), "c8p_fine": code_sha()})
        c8p.ct._jdump(out / "reading_late.json", rd)
        print(json.dumps({"R_late_final": rd["R_late_final"], "inc_L_over_inc_up": round(ratio, 4)}))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
