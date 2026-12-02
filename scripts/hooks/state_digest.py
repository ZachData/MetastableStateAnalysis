"""STATE.md on stdin → the start hook's digest on stdout (STATE Blocked 196 (ii) (b), the user's, 2026-12-02).

The whole file (≈ 44 kB) is cut to a ~2 kB preview plus a saved file (`LESSONS.md` 9), so sessions
read it twice. The digest keeps what a session acts on: the head (title, Last updated, What this is),
"## Now", the **open** items of "## Blocked on the user" and "## Open PRs and branches". An item is
dropped when it opens with a decided / closed / cleared marker (``*(Decided``, ``*(Closed``,
``*(Cleared``) and carries no "Still yours" remnant. The other sections are named on one line at
the end with the command that prints them. If the digest is over ``BUDGET`` bytes, a first line
says so, so a cut preview is noticed rather than read as the whole.
"""
from __future__ import annotations

import re
import sys

KEEP = ("## Now", "## Blocked on the user", "## Open PRs and branches")
BUDGET = 24_000
_ITEM = re.compile(r"(?m)(?:^|(?<= · ))(?=\d+\. )")
_DONE = re.compile(r"^\d+\. \*\((?:Decided|Closed|Cleared)\b")


def open_items(body: str) -> tuple[str, int]:
    """The Blocked section with fully decided items removed; returns (text, number dropped)."""
    lines, dropped = [], 0
    for line in body.splitlines():
        if not re.match(r"\d+\. ", line):
            lines.append(line)
            continue
        parts = [p for p in _ITEM.split(line) if p]
        keep = []
        for p in parts:
            p = p.rstrip().removesuffix("·").rstrip()
            if _DONE.match(p) and "Still yours" not in p and "still yours" not in p:
                dropped += 1
            else:
                keep.append(p)
        if keep:
            lines.append(" · ".join(keep))
    return "\n".join(lines) + "\n", dropped


def digest(text: str) -> str:
    if not any(re.search(rf"(?m)^{re.escape(k)}", text) for k in KEEP):
        return text                                   # not STATE's layout: print it whole
    secs = re.split(r"(?m)^(?=## )", text)
    out, omitted, dropped = [secs[0]], [], 0
    for s in secs[1:]:
        title = s.splitlines()[0]
        if title.startswith("## What this is"):
            out.append(s)
        elif title.startswith(KEEP[1]):
            body, dropped = open_items(s)
            out.append(body)
        elif title.startswith(KEEP):
            out.append(s)
        else:
            omitted.append(title[3:].split(" (")[0])
    tail = (f"\n[session_state] digest: {dropped} decided Blocked items dropped; sections not printed: "
            + "; ".join(omitted) + ". Full file: `git show origin/main:STATE.md` (Hazards and Map are there).\n")
    body = "".join(out).rstrip() + "\n" + tail
    n = len(body.encode())
    if n > BUDGET:
        body = (f"[session_state] digest is {n} bytes, over its {BUDGET} budget: the preview may be cut; "
                "move detail out of Now / Blocked (STATE rule 6).\n") + body
    return body


if __name__ == "__main__":
    sys.stdout.write(digest(sys.stdin.read()))
