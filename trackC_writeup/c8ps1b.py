"""
trackC_writeup/c8ps1b.py — C8′ (s1′b): (s1)'s weight patching on the smaller early arm BKM_3
(`design-C8ps1b.md`). Runs `c8ps1` unchanged with the arm swapped (A = BKM_3, 1.4227 over 257–272,
the third order; B = BK_3), plus (s1′a)'s six-MLP partition "P" (`c8ps3.spec_p`). The code hash
recorded in every record is that of `c8ps1.py` and this file together.

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    python -m trackC_writeup.c8ps1b ka --out "$METS_DATA/trackC/c8p/2026-12-07-s1b"
    python -m trackC_writeup.c8ps1b records --out … --partition M P      # GPU
    python -m trackC_writeup.c8ps1b records --out … --partition L        # GPU
    python -m trackC_writeup.c8ps1b read --out …                         # CPU
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

from trackA_force.a1a import REPO
from trackC_writeup import c8ps1 as s1

ARM = "BKM_3"
A_ROOT = s1.HDD / "n2" / ARM
PARTITIONS = ("L", "M", "P")
DESIGN = "trackC_writeup/design-C8ps1b.md"
_spec_s1 = s1.spec


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8ps1.py", "trackC_writeup/c8ps1b.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def spec(partition: str, keys: Sequence[str], b: Optional[int] = None):
    """(s1)'s partitions, plus "P": the six MLPs as their own groups (`c8ps3.spec_p`)."""
    if partition == "P":
        from trackC_writeup import c8ps3 as s3
        return s3.spec_p(keys)
    return _spec_s1(partition, keys, b)


def stored(arm: str, s: int, key: str) -> dict:
    """BKM_3's and BK_3's stored records are both (n2)'s; (p)'s reading only pins BKM_3's S."""
    from trackC_writeup import c8pn2 as n2
    if arm not in (ARM, s1.TWIN):
        raise s1.C8ps1Refused(f"stored records for {arm}")
    return json.loads(n2.rec_path(s1.N2_OUT, arm, s, key).read_text())


def install() -> None:
    """Point `c8ps1` at BKM_3. Idempotent; every `c8ps1` function reads these globals at call time."""
    s1.ARM = ARM
    s1.A_ROOT = A_ROOT
    s1.code_sha = code_sha
    s1.spec = spec
    s1.stored = stored
    s1.PARTITIONS = PARTITIONS


def main(argv: Optional[Sequence[str]] = None) -> int:
    install()
    rc = s1.main(argv)
    args = list(argv) if argv is not None else __import__("sys").argv[1:]
    if rc == 0 and args and args[0] == "read":
        from core.records import write_record
        out = Path(args[args.index("--out") + 1]).resolve()
        f = out / "reading.json"
        body = {k: v for k, v in json.loads(f.read_text()).items() if k != "_populated"}
        body.update(design=DESIGN, s1_design=body.get("design"), arm=ARM)
        write_record(f, body, require=(("partitions",),),
                     allow_constant={"checks": "every check is True when it passes"})
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
