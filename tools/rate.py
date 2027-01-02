"""
tools/rate.py — seconds per update from a training log, for a run-time estimate (LESSONS 1).

`wall_s` restarts at every resume, so a rate is read **per segment**: (last wall_s − first) over
the updates between them. The estimate a design quotes is this, not `wall_s / step`.

    python3 tools/rate.py data/trackC/x19d/Pi/train_log.jsonl --until 1000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Sequence


def segments(lines: Sequence[str]) -> List[List[dict]]:
    """The update records, split at each `segment` line and wherever the step or clock goes back."""
    out: List[List[dict]] = [[]]
    for line in lines:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:                 # a line cut by a kill
            continue
        if "segment" in r:
            out.append([])
        elif "step" in r and "wall_s" in r:
            last = out[-1][-1] if out[-1] else None
            if last and (r["step"] <= last["step"] or r["wall_s"] < last["wall_s"]):
                out.append([])
            out[-1].append(r)
    return [s for s in out if s]


def rate(segs: Sequence[Sequence[dict]]) -> Optional[float]:
    """Seconds per update over every segment with two or more records; None if there is none."""
    secs = updates = 0.0
    for s in segs:
        if len(s) > 1:
            secs += s[-1]["wall_s"] - s[0]["wall_s"]
            updates += s[-1]["step"] - s[0]["step"]
    return secs / updates if updates else None


def recent(segs: Sequence[Sequence[dict]], n: int) -> Optional[float]:
    """Seconds per update over the last ``n`` records of the latest segment: the rate under the load the run shares
    now, which ``rate`` averages with earlier loads (LESSONS 1, 12-30). None under two records."""
    tail = list(segs[-1])[-n:] if segs else []
    return rate([tail]) if len(tail) > 1 else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="rate", description=__doc__.split("\n\n")[0])
    p.add_argument("log", type=Path)
    p.add_argument("--until", type=int, help="the last update, for the time left")
    p.add_argument("--recent", type=int, help="rate over the latest segment's last N records (the current load)")
    a = p.parse_args(argv)
    segs = segments(a.log.read_text().splitlines())
    r = recent(segs, a.recent) if a.recent else rate(segs)
    if r is None:
        print("no segment with two updates yet")
        return 1
    last = segs[-1][-1]["step"]
    over = f"the last {a.recent} records" if a.recent else f"{len(segs)} segment(s)"
    msg = f"{r:.2f} s/update over {over}; at update {last}"
    if a.until:
        msg += f"; {max(a.until - last, 0) * r / 3600:.2f} h to {a.until}"
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
