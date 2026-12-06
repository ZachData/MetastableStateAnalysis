"""
tools/state_slim.py — move decided "Blocked on the user" items out of STATE.md, verbatim, into
docs/state_log.md, and check that nothing was dropped (`LESSONS.md` 9, 2026-12-02; #413 review,
finding 2: the first move's script was not committed).

    python tools/state_slim.py blocked            # dry run: what would move, what stays
    python tools/state_slim.py blocked --apply    # move, then verify
    python tools/state_slim.py verify OLD NEW     # every span removed from OLD's lines is in the log

An item moves only if it opens with a decided marker (``*(Decided``, ``*(Done``, ``*(Closed``, …)
and carries no open remnant (`OPEN`); everything else stays. The filter is a regex, so read the
dry run's list before applying (#413, Worth challenging 2).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE, LOG = ROOT / "STATE.md", ROOT / "docs/state_log.md"
SECTION = "## Blocked on the user: decided items"
#: an item starts at a number list ("194. ", "83–85. ", "44, 50. ") followed by *( or ** or ~~,
#: at a line's start or after the " · " that chains items: never mid-sentence, so "tier 1. **D4"
#: inside an item is not a new one (#420 review: Blocked 169 was cut there), and "112, 113." is one.
#: Also after a closed stub's ")* ": items chained with a plain space ("… text: log.)* 206. *(Decided")
#: were one item to the split, and on 2026-12-03 a line opening with a decided stub carried the open
#: items 208 and 210 out of STATE with it.
SPLIT = re.compile(r"(?:(?<=· )|(?<=\)\* )|^)(?=(?:~~)?\d{1,3}(?:(?:, |–)\d{1,3})*\. (?:\*\(|\*\*|~~))",
                   re.M)
#: An open item's opener inside text about to move ("… fixed. 210. **After"): refused, not moved.
EMBEDDED_OPEN = re.compile(r"(?<=[.)] )\d{2,3}\. \*\*")
DEC = re.compile(r"^(?:~~)?([\d,– ]+)\. \*\((?:Decided|Done|Closed|Both decided|All decided|"
                 r"Two decisions|D1 and D2 taken)")
OPEN = re.compile(r"whether the next unit reads L0|Still yours|\*\*Still|still open|Still open|"
                  r"not yet decided|undecided|closes when|yours, open|Open:|\(open\)")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"(\s*·\s*)+", " · ", s)).strip(" ·")


def split_blocked(lines: list[str]) -> tuple[list[str], list[str], list[str]]:
    """(new lines, moved items, decided ids kept for an open remnant)."""
    start, end = lines.index("## Blocked on the user"), lines.index("## Open PRs and branches")
    out, moved, kept = list(lines), [], []
    for i in range(start + 1, end):
        line = lines[i]
        if not re.match(r"^(?:~~)?\d", line) and " · " not in line:
            continue
        parts, keep = [p for p in SPLIT.split(line) if p], []
        for p in parts:
            m = DEC.match(p)
            if m and not OPEN.search(p):
                if EMBEDDED_OPEN.search(p):
                    sys.exit(f"REFUSE: item {m.group(1)} would carry an open item with it "
                             f"({EMBEDDED_OPEN.search(p).group(0)!r}); put ' · ' between them first")
                moved.append(p.rstrip().rstrip("·").rstrip())
                continue
            if m:
                kept.append(m.group(1))
            keep.append(p)
        new = re.sub(r"(\s*·\s*)+$", "", "".join(keep).rstrip())
        out[i] = re.sub(r"\s*·\s*(·\s*)+", " · ", new)
    body = [x for x in out[start + 1:end] if x.strip()]
    return out[:start + 1] + body + [""] + out[end:], moved, kept


def verify(old: list[str], new: list[str], log: str, old_log: str) -> list[str]:
    """Each line of OLD not in NEW, minus the spans present in LOG, must survive chunk by chunk
    (split at " · " and "|") somewhere in NEW, since kept items may move between lines. Text
    added in NEW (pointers, closure markers) is allowed; text missing from both is reported, and
    so is any line the unit overwrote on purpose (the caller reads the list)."""
    bad = []
    before = {x.strip() for x in re.split(r"\n\n+", old_log) if x.strip()}
    # only text the move added to the log excuses a removal (CodeRabbit on #416: older history
    # that happens to hold the same text must not)
    pool = [x.strip() for x in re.split(r"\n\n+", log) if x.strip() and x.strip() not in before]
    newset = set(new)
    whole = _norm(" ".join(new))
    for line in old:
        if line in newset or not line.strip():
            continue
        r = line
        for span in pool:
            if span in r:
                r = r.replace(span, "", 1)
        lost = [c for c in (_norm(x) for x in re.split(r" · |\|", r)) if c and c not in whole]
        if lost:
            bad.append(f"{line[:60]}… lost: {lost[0][:80]}")
    return bad


def _head_log() -> str:
    """The committed log, so the default check counts only text added since HEAD (#419 review)."""
    import subprocess
    r = subprocess.run(["git", "show", "HEAD:docs/state_log.md"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("REFUSE: no committed docs/state_log.md to compare with; pass --old-log")
    return r.stdout


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="state_slim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("blocked")
    b.add_argument("--apply", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("old")
    v.add_argument("new")
    v.add_argument("--old-log", help="the log before the move (default: HEAD's docs/state_log.md); "
                                     "only text added since excuses a removal")
    a = ap.parse_args(argv)
    if a.cmd == "verify":
        bad = verify(Path(a.old).read_text().split("\n"), Path(a.new).read_text().split("\n"),
                     LOG.read_text(), Path(a.old_log).read_text() if a.old_log else _head_log())
        print(f"{len(bad)} line(s) lost text" + "".join(f"\n  {x}" for x in bad))
        return 1 if bad else 0
    old = STATE.read_text().split("\n")
    new, moved, kept = split_blocked(old)
    print(f"{len(moved)} item(s) would move, {sum(len(x.encode()) for x in moved)} bytes; "
          f"decided but kept (open remnant): {kept}")
    for x in moved:
        print("  ", x[:100])
    if not a.apply or not moved:
        return 0
    log = LOG.read_text()
    if SECTION not in log:
        sys.exit(f"REFUSE: {LOG} has no '{SECTION}' section")
    k = log.index("\n\n", log.index("in STATE.\n", log.index(SECTION)))
    import subprocess
    import time
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                         text=True).stdout.strip() or "?"
    batch = f"\n\n*Moved {time.strftime('%Y-%m-%d')}, verbatim from `STATE.md` at `{sha}`:*"
    new_log = log[:k] + batch + "".join("\n\n" + x for x in moved) + log[k:]
    bad = verify(old, new, new_log, log)            # checked before anything is written
    if bad:
        sys.exit(f"REFUSE: the move would lose text from {len(bad)} line(s): {bad[:3]}")
    for target, text in ((LOG, new_log), (STATE, "\n".join(new))):
        tmp = target.with_name(target.name + ".slim.tmp")
        tmp.write_text(text)
        os.replace(tmp, target)
    print(f"moved; STATE.md now {STATE.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
