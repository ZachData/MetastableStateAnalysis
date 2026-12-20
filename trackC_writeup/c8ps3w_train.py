"""C8′ (s3w) (`design-C8ps3w.md`, Blocked 251 (b), (s3h) Parked (i)): F256 / H256 split by m and v. Four runs, XFH_3,
XFH0_3, XHF_3, XHF0_3, trained by `c8ps3t_train`'s own loop under its own checks, so the cells are (s3t)'s recipe with
G256 replaced by H256.

`c8ps3t_train` is not edited (its hash binds (s3t)'s runs): at call time this module adds H256 to its ``SOURCES``,
these four rows to its ``RUNS`` (`extend`, refusing any clash) and points its ``ROOT`` at this unit's root, then runs
its ``main``. Its own pairing check (`check_table`, over (s3t)'s arms) still runs; this table's is `check_table` here.
This file's own sha256 is written beside each run (``wrapper.json``) and checked by the reader.

    python -m trackC_writeup.c8ps3w_train train --run XFH_3      # ≈ 43 GPU-min each
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

from trackA_force.a1a import REPO
from trackC_writeup import c8ps3t_train as tt

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/s3w")
#: H256 as (s3h)'s gate recorded it (`status-C.md` "C8′ (s3h)")
SOURCES = {"H256": (tt.HDD / "s3h" / "H256" / "state256.pt", "f609d5c3ec48")}
#: run → (m's source, v's source, whether 1.58 × the peak over 257–272)
RUNS = {"XFH_3": ("F256", "H256", True), "XFH0_3": ("F256", "H256", False),
        "XHF_3": ("H256", "F256", True), "XHF0_3": ("H256", "F256", False)}
CONTROL = {"XFH_3": "XFH0_3", "XHF_3": "XHF0_3"}
WRAPPER = "wrapper.json"


class C8ps3wTrainRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps3w_train.py").read_bytes()).hexdigest()[:12]


def check_table(runs: dict = RUNS, control: dict = CONTROL) -> None:
    """Each arm and its control share both sources; the two arms take opposite sources for m and v (F and H)."""
    for arm, ctl in control.items():
        if runs[arm][:2] != runs[ctl][:2] or not runs[arm][2] or runs[ctl][2]:
            raise C8ps3wTrainRefused(f"{arm} / {ctl}: {runs[arm]} against {runs[ctl]}")
    a, b = (runs[r][:2] for r in control)
    if a != b[::-1] or a[0] == a[1] or set(a) != {"F256", "H256"}:
        raise C8ps3wTrainRefused(f"the arms' sources {a}, {b} are not F/H's off-diagonal pair")


def extend() -> None:
    """Add H256 and this table's rows to `c8ps3t_train` (idempotent); refuses a clash with what it holds otherwise."""
    for k, v in SOURCES.items():
        if tt.SOURCES.get(k, v) != v:
            raise C8ps3wTrainRefused(f"{k}: c8ps3t_train holds {tt.SOURCES[k]}, not {v}")
    for r, row in RUNS.items():
        if tt.RUNS.get(r, row) != row:
            raise C8ps3wTrainRefused(f"{r}: c8ps3t_train holds {tt.RUNS[r]}, not {row}")
    tt.SOURCES.update(SOURCES)
    tt.RUNS.update(RUNS)


def bind(run: str) -> dict:
    """Write (or, on a resume, check) this file's sha256 beside the run."""
    if run not in RUNS:
        raise C8ps3wTrainRefused(f"run {run}")
    d = ROOT / run
    d.mkdir(parents=True, exist_ok=True)
    want = {"c8ps3w_train": code_sha()}
    p = d / WRAPPER
    if p.exists():
        got = json.loads(p.read_text())
        if got != want:
            raise C8ps3wTrainRefused(f"{run} was started by other wrapper code: {got}")
    else:
        p.write_text(json.dumps(want) + "\n")  # json-writer: a code digest, read back by the reader's check
    return want


def main(argv: Optional[Sequence[str]] = None) -> int:
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] != ["train"] or "--root" in args or "--run" not in args \
            or args[args.index("--run") + 1] not in RUNS:
        raise C8ps3wTrainRefused(f"usage: train --run {'|'.join(RUNS)} [c8ps3t_train's options but --root]; "
                                 f"got {args}")
    check_table()
    extend()
    tt.check_table()
    tt.ROOT = ROOT          # this process only: `_start_state` and the default --root read the module's ROOT
    bind(args[args.index("--run") + 1])
    return tt.main(args + ["--root", str(ROOT)])


if __name__ == "__main__":
    raise SystemExit(main())
