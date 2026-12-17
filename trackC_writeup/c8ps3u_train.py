"""C8′ (s3t)'s diagonal re-run: XFF_3 and XFF0_3, F256's whole Adam state (m and v both F's) on A0's 256 weights,
trained by `c8ps3t_train`'s own loop, so the diagonal cell S_FF is measured by the code that trained the
off-diagonal cells (`design-C8ps3t.md` "Amended 2026-12-17: the diagonal re-run"; the user's answer to #487's
review, finding 4).

The gap between this S_FF and (s3f)'s (trained by `c8ps3f_train`, 12-12) is one re-run of one cell: run noise plus
the old trainer's code. The reader turns it into the allowance its wording uses (`c8ps3t.describe`).

`c8ps3t_train` is not edited (its hash binds the four runs already trained): this module adds its two rows to
`c8ps3t_train.RUNS` at call time (`extend`) and runs that module's `main`. `c8ps3t_train.CONTROL` is left alone (its
`check_table` reads exactly the two off-diagonal arms); the pairing here is `CONTROL`. This file's own sha256 is
written beside each run (`wrapper.json`) and checked by the reader.
"""
from __future__ import annotations

import hashlib
import json
from typing import Optional, Sequence

from trackA_force.a1a import REPO
from trackC_writeup import c8ps3t_train as tt

#: run → (m's source, v's source, whether 1.58 × the peak over 257–272): the (s3f) cell, under (s3t)'s loop
RUNS = {"XFF_3": ("F256", "F256", True), "XFF0_3": ("F256", "F256", False)}
CONTROL = {"XFF_3": "XFF0_3"}
WRAPPER = "wrapper.json"


class C8ps3uTrainRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps3u_train.py").read_bytes()).hexdigest()[:12]


def extend() -> None:
    """Add this table's rows to `c8ps3t_train.RUNS` (idempotent); refuses a clash with a row it holds otherwise."""
    for r, row in RUNS.items():
        if tt.RUNS.get(r, row) != row:
            raise C8ps3uTrainRefused(f"{r}: c8ps3t_train holds {tt.RUNS[r]}, not {row}")
    tt.RUNS.update(RUNS)


def bind(run: str) -> dict:
    """Write (or, on a resume, check) this file's sha256 beside the run."""
    if run not in RUNS:
        raise C8ps3uTrainRefused(f"run {run}")
    d = tt.ROOT / run
    d.mkdir(parents=True, exist_ok=True)
    want = {"c8ps3u_train": code_sha()}
    p = d / WRAPPER
    if p.exists():
        got = json.loads(p.read_text())
        if got != want:
            raise C8ps3uTrainRefused(f"{run} was started by other wrapper code: {got}")
    else:
        p.write_text(json.dumps(want) + "\n")  # json-writer: a code digest, read back by the reader's check
    return want


def main(argv: Optional[Sequence[str]] = None) -> int:
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] != ["train"] or "--root" in args or "--run" not in args \
            or args[args.index("--run") + 1] not in RUNS:
        raise C8ps3uTrainRefused(f"usage: train --run {'|'.join(RUNS)} [c8ps3t_train's options but --root]; "
                                 f"got {args}")
    extend()
    tt.check_table()
    bind(args[args.index("--run") + 1])
    return tt.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
