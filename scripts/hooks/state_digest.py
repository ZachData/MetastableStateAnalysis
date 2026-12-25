"""STATE.md on stdin → the start hook's digest on stdout (STATE Blocked 196 (ii) (b), the user's, 2026-12-02).

Claude Code saves hook output over 10,000 characters to a file and shows a ~2,000-character
preview (its hooks documentation; `/challenge-pr` on #424, finding 1), so the whole STATE (≈ 44 kB)
reached sessions as a preview and was read twice (`LESSONS.md` 9). The digest keeps what a session
acts on and fits under ``BUDGET`` characters, the hook's own lines included (``reserve``).
**When the whole file fits that budget it is printed whole** (the user's, 2026-12-10; #424's digest
had dropped "Direction check", "Where things stand", "Machine", "Hazards" and "Map" from a STATE that fit),
with a last line saying so. Otherwise the digest:

- the head (title, Last updated), What this is, "## Now", the **open** items of "## Blocked on the
  user" and "## Open PRs and branches". An item is dropped when it opens with a decided / closed /
  cleared marker (``*(Decided``, ``*(Closed``, ``*(Cleared``) and carries no "Still yours" remnant.
- If that is still over budget, every long line (a Now row, an open item, Last updated, the PR
  paragraph) is cut to one common length, the largest that fits, ending ``…``. The last line
  names what was cut or left out and the command for the whole file.
- A kept section that is missing (renamed) is named on the first line (#424, finding 2).
"""
from __future__ import annotations

import os
import re
import sys

KEEP = ("## Now", "## Blocked on the user", "## Open PRs and branches")
BUDGET = 9_500                      # characters, under the 10,000 cap with room for nothing else
_NUM = r"(?:\*\*)?\d+\.(?:\*\*)? "
_ITEM = re.compile(rf"(?m)(?:^|(?<= · ))(?={_NUM})")
_DONE = re.compile(rf"^{_NUM}\*\((?:Decided|Closed|Cleared)\b")
FULL = f"`git show {os.environ.get('STATE_REF', 'origin/main')}:STATE.md`"


def open_items(body: str) -> tuple[list[str], int]:
    """The Blocked section's lines with fully decided items removed, one item per line."""
    lines, dropped = [], 0
    for line in body.splitlines():
        if not re.match(_NUM, line):
            lines.append(line)
            continue
        for p in (q for q in _ITEM.split(line) if q):
            p = p.rstrip().removesuffix("·").rstrip()
            if _DONE.match(p) and "till yours" not in p:
                dropped += 1
            else:
                lines.append(p)
    return lines, dropped


def _cut(lines: list[str], cap: int) -> tuple[list[str], int]:
    out, n = [], 0
    for l in lines:
        if len(l) > cap:
            out.append(l[:cap].rstrip() + " …")
            n += 1
        else:
            out.append(l)
    return out, n


def digest(text: str, budget: int = BUDGET, reserve: int = 0, whole_if_fits: bool = True) -> str:
    if not any(re.search(rf"(?m)^{re.escape(k)}", text) for k in KEEP):
        return text                                   # not STATE's layout: print it whole
    if whole_if_fits:                                 # the user's, 2026-12-10: whole when it fits
        whole = text.rstrip() + f"\n\n[session_state] whole STATE.md ({len(text):,} characters, under the {budget:,} budget).\n"
        if len(whole) + reserve <= budget:
            return whole
    secs = re.split(r"(?m)^(?=## )", text)
    lines, omitted, dropped, seen = secs[0].splitlines(), [], 0, set()
    for s in secs[1:]:
        title = s.splitlines()[0]
        k = next((k for k in KEEP if title.startswith(k)), None)
        if k == KEEP[1]:
            body, dropped = open_items(s)
            lines += body
        elif k or title.startswith("## What this is"):
            lines += s.splitlines()
        else:
            omitted.append(title[3:].split(" (")[0])
        if k:
            seen.add(k)
    missing = [k for k in KEEP if k not in seen]

    def render(ls, cut):
        head = (f"[session_state] digest: kept section(s) not found, so not printed: "
                f"{'; '.join(m[3:] for m in missing)}. Read {FULL}.\n") if missing else ""
        tail = (f"\n[session_state] digest: {dropped} decided Blocked items dropped"
                + (f"; {cut} long lines cut to fit {budget} characters (…)" if cut else "")
                + f"; sections not printed: {'; '.join(omitted)}. Whole file: {FULL}.\n")
        return head + "\n".join(ls).rstrip() + "\n" + tail

    body = render(lines, 0)
    if len(body) + reserve <= budget:
        return body
    lo, hi = 40, max(len(l) for l in lines)
    while lo < hi:                                     # the largest common cap that fits
        mid = (lo + hi + 1) // 2
        ls, n = _cut(lines, mid)
        if len(render(ls, n)) + reserve <= budget:
            lo = mid
        else:
            hi = mid - 1
    ls, n = _cut(lines, lo)
    return render(ls, n)


if __name__ == "__main__":
    reserve = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    sys.stdout.write(digest(sys.stdin.read(), reserve=reserve))
