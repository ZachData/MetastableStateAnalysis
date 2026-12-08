"""C8′ (s1′b): partition P's builder check as its own record (`/challenge-pr` on #473, round 2, finding 4).

(s1)'s `builder_check` loops over its own partitions ("L", "M", "b"), so the (s1′b) reading's check 1
never covered the wrapper's "P". This writes, beside the reading and without touching `c8ps1b.py`
(whose hash the hybrids carry), the check (s1′a)'s `ka` makes: M0 … M5 cover every MLP parameter once,
and in(all six) equals (s1)'s in(MLP), at each of (s1)'s states for BKM_3 against BK_3.

    python -m trackC_writeup.c8ps1bp --out data/trackC/c8p/2026-12-07-s1b
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Mapping, Optional, Sequence


def check_state(A: Mapping, B: Mapping) -> dict:
    """Counts for one state: MLP parameters, those P covers, and entries where in(all six) = in(MLP)."""
    import torch
    from trackC_writeup import c8ps1 as s1
    from trackC_writeup import c8ps3 as s3
    keys = [k for k in A if s1.where_safe(k)]
    sp = s3.spec_p(keys)
    mlp = [k for k in keys if s1.where(k)[1] == "MLP"]
    cov = s1.coverage(sp, {k: tuple(A[k].shape) for k in keys})
    h_all = s1.hybrid(B, A, s1._union(sp))
    h_mlp = s1.hybrid(B, A, s1.spec("M", keys)["MLP"])
    n_eq = sum(torch.equal(h_all[k], h_mlp[k]) for k in keys)
    return {"groups": sorted(sp), "n_mlp_params": len(mlp), "n_covered": len(cov),
            "covers_exactly": sorted(cov) == sorted(mlp) and sorted(sp) == [f"M{b}" for b in range(6)],
            "n_entries": len(keys), "n_in_all_equals_in_mlp": int(n_eq)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    from core.records import write_record
    from trackC_writeup import c8ps1 as s1
    from trackC_writeup import c8ps1b as w
    ap = argparse.ArgumentParser(prog="c8ps1bp")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    w.install()
    per = {}
    for s in s1.STATES:
        per[str(s)] = check_state(s1._sd(s1.A_ROOT, s), s1._sd(s1.B_ROOT, s))
    ok = all(v["covers_exactly"] and v["n_in_all_equals_in_mlp"] == v["n_entries"] for v in per.values())
    rec = {"what": "partition P's builder check for (s1′b) (design-C8ps1b.md check 1)",
           "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12], "arm": s1.ARM,
           "a_root": str(s1.A_ROOT), "b_root": str(s1.B_ROOT), "pass": ok, "states": per}
    write_record(Path(a.out) / "p_builder.json", rec, require=["states"],
                 allow_constant={"states": "the counts are the same model's at every state"})
    print(json.dumps({"pass": ok, "states": per}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
