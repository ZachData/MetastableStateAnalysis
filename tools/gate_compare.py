"""Compare two gate records leaf by leaf, ignoring top-level `meta` and `seconds`; floats agree to
`--rel` (default 1e-9), NaN equals NaN. Exit 1 and list the first differences otherwise.

Used by B7′ unit 2 (#455's `/challenge-pr`, finding 2): the re-gate on `b7p_sink` choice 23 must
reproduce unit 1b's `gate.json` in every arm before the read runs.

    python tools/gate_compare.py <a/gate.json> <b/gate.json> [--rel 1e-9]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, List

SKIP = ("meta", "seconds")


def differences(a: Any, b: Any, rel: float = 1e-9) -> List[str]:
    out: List[str] = []

    def walk(x, y, p):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if p == "" and k in SKIP:
                    continue
                if k not in x or k not in y:
                    out.append(f"{p}/{k}: missing in {'a' if k not in x else 'b'}")
                else:
                    walk(x[k], y[k], f"{p}/{k}")
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                out.append(f"{p}: length {len(x)} vs {len(y)}")
                return
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{p}[{i}]")
        elif isinstance(x, bool) or isinstance(y, bool) or not (isinstance(x, float) or isinstance(y, float)):
            if x != y or type(x) is not type(y):
                out.append(f"{p}: {x!r} vs {y!r}")
        else:
            ok = (type(x) is type(y)
                  and (x == y or (math.isnan(x) and math.isnan(y))
                       or abs(x - y) <= rel * max(abs(x), abs(y))))
            if not ok:
                out.append(f"{p}: {x!r} vs {y!r}")

    walk(a, b, "")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--rel", type=float, default=1e-9)
    ar = ap.parse_args(argv)
    with open(ar.a) as f, open(ar.b) as g:
        d = differences(json.load(f), json.load(g), ar.rel)
    print(f"{len(d)} differences")
    print("\n".join(d[:40]))
    return 1 if d else 0


if __name__ == "__main__":
    sys.exit(main())
