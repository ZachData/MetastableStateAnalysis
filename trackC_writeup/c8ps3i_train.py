"""C8′ (s3i) (`design-C8ps3i.md`, Blocked 251 (c)): a fifth foreign-but-matched Adam state, I256 (order seed 6), and
its arms XI_3 / XI0_3, run by `c8pforeign_train`'s own code.

`c8pforeign_train` is not edited (its hash binds (s3h)'s runs): at call time this module adds ``"I": 6`` to its
``STATES`` (`extend`, refusing a clash) and runs its ``main`` with ``--state I``. This file's sha256 is written beside
each run (``wrapper.json``) and checked by the reader.

    python -m trackC_writeup.c8ps3i_train train --run I256      # ≈ 2 GPU-h
    python -m trackC_writeup.c8ps3i_train gate                  # CPU, write-once
    python -m trackC_writeup.c8ps3i_train train --run XI_3      # ≈ 43 GPU-min each
"""
from __future__ import annotations

import hashlib
import json
from typing import Optional, Sequence

from trackA_force.a1a import REPO
from trackC_writeup import c8pforeign_train as tf

LETTER, SEED = "I", 6
RUNS = ("I256", "XI_3", "XI0_3")
WRAPPER = "wrapper.json"


class C8ps3iTrainRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps3i_train.py").read_bytes()).hexdigest()[:12]


def extend() -> None:
    """Add state I to `c8pforeign_train.STATES` (idempotent); refuses if the letter or the seed is taken otherwise."""
    if tf.STATES.get(LETTER, SEED) != SEED:
        raise C8ps3iTrainRefused(f"state {LETTER}: c8pforeign_train holds seed {tf.STATES[LETTER]}")
    if any(v == SEED for k, v in tf.STATES.items() if k != LETTER):
        raise C8ps3iTrainRefused(f"order seed {SEED} is another state's: {tf.STATES}")
    tf.STATES[LETTER] = SEED


def bind(run: str) -> dict:
    """Write (or, on a resume, check) this file's sha256 beside the run (or beside I256 for the gate)."""
    if run not in RUNS:
        raise C8ps3iTrainRefused(f"run {run}")
    d = tf.ROOT_OF(LETTER) / run
    d.mkdir(parents=True, exist_ok=True)
    want = {"c8ps3i_train": code_sha(), "design": "trackC_writeup/design-C8ps3i.md"}
    p = d / WRAPPER
    if p.exists():
        got = json.loads(p.read_text())
        if got != want:
            raise C8ps3iTrainRefused(f"{run} was started by other wrapper code: {got}")
    else:
        p.write_text(json.dumps(want) + "\n")  # json-writer: a code digest, read back by the reader's check
    return want


def main(argv: Optional[Sequence[str]] = None) -> int:
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if "--state" in args or "--root" in args:
        raise C8ps3iTrainRefused(f"--state and --root are this wrapper's: got {args}")
    if args[:1] == ["train"] and "--run" in args and args[args.index("--run") + 1] in RUNS:
        run = args[args.index("--run") + 1]
    elif args == ["gate"]:
        run = "I256"
    else:
        raise C8ps3iTrainRefused(f"usage: train --run {'|'.join(RUNS)} [options] | gate; got {args}")
    extend()
    bind(run)
    return tf.main(["--state", LETTER] + args)


if __name__ == "__main__":
    raise SystemExit(main())
