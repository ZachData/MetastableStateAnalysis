"""
tools/session_cost.py -- what a Claude Code session cost, read off its transcript.

    python tools/session_cost.py ~/.claude/projects/<project>/<session>.jsonl
    python tools/session_cost.py <transcript> --row "unit name" --pr "#66"

Stdlib only. The transcript is one JSON record per line. What is counted:

- **Model calls**: distinct `message.id` over `assistant` records. One API call
  is written as several records (thinking, text, each tool_use), all carrying
  the same `usage`, so counting records would over-count by ~2-3x.
- **Context per call**: `input_tokens + cache_read_input_tokens +
  cache_creation_input_tokens`, i.e. everything the model re-read that call.
  Total is the sum over calls, peak the max. This, not tool output, is the
  cost driver (`LESSONS.md` lesson 9).
- **Output tokens**: `output_tokens` per call, summed.
- **Tool results**: characters of each `tool_result`, attributed to the tool
  named by the matching `tool_use` id. Characters, not tokens (~4 chars/token).
- **Files read**: `file_path` of every `Read` call, with offset/limit if given.
- **Carry** (per-read attribution, ROADMAP §5, `LESSONS.md` 9), in tokens: each
  call's context growth over the previous call (the difference of the two
  calls' contexts, i.e. what entered since; not `cache_creation_input_tokens`,
  which an expired cache inflates to the whole prefix) times the main-session
  calls after it, until the context next shrinks (a compaction or clear). The
  growth is labelled by what arrived in between: the tool results (path or
  description), else the assistant's own output and the user's text. The first
  call's whole context is the fixed part (system prompt, tools, `CLAUDE.md`,
  memory, the start hook's output). The report gives the top segments and the
  shares of total context that are fixed and that came with tool results. Cache
  reads are cheaper per token than fresh input, so carry ranks what drives the
  context; it is not a bill. (`/challenge-pr` on #415: the first version counted
  characters ÷ 4 and tool results only, ≈ 22 % of the context.)

What it does *not* see: tool-result size (the per-tool table) is in characters,
not tokens; a subagent's own subagents, if any; for carry, how one segment's
growth splits among several results that arrived together (all are named).
"""
import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def _result_chars(content):
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        n = 0
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    n += len(block.get("text", ""))
                elif block.get("type") == "image":
                    n += len(json.dumps(block.get("source", {})))
        return n
    return 0


def analyse(lines):
    """Return a dict of cost figures from an iterable of transcript lines."""
    usage_by_id = {}      # message.id -> usage (last record for that id wins)
    model_by_id = {}      # message.id -> model
    tool_names = {}       # tool_use id -> tool name
    reads = []            # (file_path, offset, limit)
    results = []          # (chars, tool name, tool_use id)
    result_pos = []       # position of each result, aligned with `results`
    labels = {}           # tool_use id -> what produced it (a path, a description)
    first_pos = {}        # message.id -> position of its first record
    uses = {}             # tool_use id -> (launching message.id, kind, model)
    tasks = {}            # task id -> launch facts
    notified = {}         # task id or tool_use id -> position of its last notification
    bad_lines = 0
    for pos, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            bad_lines += 1
            continue
        if rec.get("type") == "attachment":      # a notification queued mid-turn
            _notifications((rec.get("attachment") or {}).get("prompt"), pos, notified)
        msg = rec.get("message")
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if rec.get("type") == "assistant":
            mid = msg.get("id")
            if mid:
                first_pos.setdefault(mid, pos)
            if mid and isinstance(msg.get("usage"), dict):
                usage_by_id[mid] = msg["usage"]
                model_by_id[mid] = msg.get("model", "?")
            for block in content if isinstance(content, list) else []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    tool_names[block.get("id")] = block.get("name", "?")
                    inp = block.get("input") or {}
                    labels[block.get("id")] = str(inp.get("file_path") or inp.get("description")
                                                  or inp.get("command") or inp.get("skill")
                                                  or inp.get("query") or "")[:70]
                    uses[block.get("id")] = (mid, inp.get("subagent_type") or block.get("name"),
                                             inp.get("model"))
                    if block.get("name") == "Read":
                        inp = block.get("input") or {}
                        reads.append((inp.get("file_path", "?"),
                                      inp.get("offset"), inp.get("limit")))
        elif rec.get("type") == "user" and isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    tid = block.get("tool_use_id")
                    results.append((_result_chars(block.get("content")),
                                    tool_names.get(tid, "?"), tid))
                    result_pos.append(pos)
                    tur = rec.get("toolUseResult")
                    tur = tur if isinstance(tur, dict) else {}
                    task = tur.get("agentId") or tur.get("taskId") or tur.get("backgroundTaskId")
                    if task and tid in uses:
                        mid, kind, model = uses[tid]
                        tasks[task] = {"tool_use": tid, "mid": mid, "kind": kind,
                                       "model": tur.get("resolvedModel") or model,
                                       "done": pos if tur.get("status") == "completed" else None}
        if rec.get("type") == "user":
            _notifications(content if isinstance(content, str) else " ".join(
                b.get("text", "") for b in content or [] if isinstance(b, dict)), pos, notified)

    ctx_by_id = {mid: u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                 + u.get("cache_creation_input_tokens", 0) for mid, u in usage_by_id.items()}
    ctx = list(ctx_by_id.values())
    by_model = defaultdict(lambda: {"calls": 0, "context_total": 0})
    for mid, c in ctx_by_id.items():
        by_model[_short_model(model_by_id[mid])]["calls"] += 1
        by_model[_short_model(model_by_id[mid])]["context_total"] += c
    per_tool = defaultdict(lambda: [0, 0])
    for chars, name, _ in results:
        per_tool[name][0] += 1
        per_tool[name][1] += chars
    starts = sorted(first_pos[m] for m in usage_by_id)
    carry, fixed, with_results = _carry(starts, first_pos, ctx_by_id, usage_by_id,
                                        results, result_pos, labels)
    windows = {}
    for task, t in tasks.items():
        start = first_pos.get(t["mid"], 0)
        ends = [x for x in (notified.get(task), notified.get(t["tool_use"])) if x is not None]
        end = max(ends) if ends else t["done"]
        calls = {p for p in starts if p >= start and (end is None or p < end)}
        calls |= set([p for p in starts if end is not None and p > end][:1])
        windows[task] = {"kind": t["kind"], "model": _short_model(t["model"] or "?"),
                         "start": start, "calls": calls, "open": end is None}
    return {
        "calls": len(usage_by_id),
        "context_total": sum(ctx),
        "context_peak": max(ctx, default=0),
        "context_median": int(statistics.median(ctx)) if ctx else 0,
        "output_tokens": sum(u.get("output_tokens", 0) for u in usage_by_id.values()),
        "by_model": dict(by_model),
        "tool_result_chars": sum(r[0] for r in results),
        "per_tool": {k: {"calls": v[0], "chars": v[1]} for k, v in per_tool.items()},
        "largest_results": sorted(results, key=lambda r: -r[0])[:10],
        "carry_top": sorted(carry, key=lambda c: -c[0])[:10],
        "carry_fixed": fixed,
        "carry_with_results": with_results,
        "reads": reads,
        "tasks": {k: {"kind": w["kind"], "main_calls": len(w["calls"]), "open": w["open"]}
                  for k, w in windows.items()},
        "batches": _chain([w for w in windows.values() if w["kind"] == "runner"]),
        "bad_lines": bad_lines,
    }


def _carry(starts, first_pos, ctx_by_id, usage_by_id, results, result_pos, labels):
    """Token carry per segment between calls; see the module docstring.
    Returns (segments, fixed share, share that came with tool results), segments as
    (carry, growth, later calls, label)."""
    order = sorted(usage_by_id, key=lambda m: first_pos[m])
    ctx = [ctx_by_id[m] for m in order]
    pos = [first_pos[m] for m in order]
    total = sum(ctx)
    if not order or total == 0:
        return [], 0.0, 0.0
    # a call whose context is smaller than the previous one starts a new run (compaction, clear)
    runs_end, end = [0] * len(order), len(order)
    for i in range(len(order) - 1, -1, -1):
        runs_end[i] = end
        if i and ctx[i] < ctx[i - 1]:
            end = i
    segs, fixed_tok, res_tok = [], 0, 0
    for i, m in enumerate(order):
        # the context difference, not cache_creation: an expired cache re-writes the whole prefix,
        # so cache_creation can exceed what entered (CodeRabbit on #416)
        growth = ctx[i] if i == 0 or ctx[i] < ctx[i - 1] else ctx[i] - ctx[i - 1]
        later = runs_end[i] - i - 1
        reread = growth * (later + 1)          # this call and every later one in its run
        lo = pos[i - 1] if i else -1
        names = [f"{n}: {labels.get(t, '')}".rstrip(": ") for (c, n, t), rp in zip(results, result_pos)
                 if lo < rp < pos[i]]
        if i == 0:
            label, fixed_tok = "fixed context (system, tools, CLAUDE.md, memory, start hook)", reread
        elif ctx[i] < ctx[i - 1]:
            label = "context after a compaction or clear"
        else:
            label = "; ".join(names) if names else "assistant output / user text"
            res_tok += reread if names else 0
        segs.append((reread, growth, later, label[:110]))
    return segs, fixed_tok / total, res_tok / total


_NOTE = re.compile(r"<task-notification>(.*?)(?:</task-notification>|$)", re.S)


def _notifications(text, pos, notified):
    """Record `pos` against each task id and tool-use id notified in `text`."""
    if isinstance(text, list):  # content blocks: cloud transcripts write the prompt this way
        text = "\n".join(b.get("text", "") for b in text if isinstance(b, dict))
    for block in _NOTE.findall(text or ""):
        if "[Monitor expired" in block:
            continue
        for tag in ("task-id", "tool-use-id"):
            m = re.search(rf"<{tag}>([^<]+)</{tag}>", block)
            if m:
                notified[m.group(1)] = pos      # the last one wins (a resumed agent re-notifies)


def _chain(ws):
    """Merge runner windows launched inside the previous one's window."""
    out = []
    for w in sorted(ws, key=lambda w: w["start"]):
        if out and out[-1]["calls"] and w["start"] <= max(out[-1]["calls"]):
            b = out[-1]
            b["calls"] |= w["calls"]
            b["model"] += ">" + w["model"]
            b["open"] = w["open"]
        else:
            out.append(dict(w, calls=set(w["calls"])))
    return [{"model": b["model"], "main_calls": len(b["calls"]), "open": b["open"]} for b in out]


def _batches(r):
    """'3 (haiku-4-5), 5 open (haiku-4-5>sonnet-5)': main calls per runner batch."""
    return ", ".join(f"{b['main_calls']}{' open' if b['open'] else ''} ({b['model']})"
                     for b in r["batches"])


def _short_model(m):
    """'claude-haiku-4-5-20251001' -> 'haiku-4-5'."""
    parts = m.removeprefix("claude-").split("-")
    return "-".join(p for p in parts if not (p.isdigit() and len(p) == 8))


def subagents(transcript):
    """Analyse each subagent transcript beside `transcript`: [(agent type, result)]."""
    out = []
    for f in sorted(transcript.with_suffix("").glob("subagents/agent-*.jsonl")):
        meta = f.with_suffix(".meta.json")
        try:
            kind = json.loads(meta.read_text()).get("agentType", "?")
        except (OSError, json.JSONDecodeError):
            kind = "?"
        with f.open(encoding="utf-8") as fh:
            r = analyse(fh)
        if r["calls"]:
            out.append((kind, r))
    return out


def _sub_totals(subs):
    """{(agent type, model): [agents, calls, context_total]} over subagents."""
    tot = defaultdict(lambda: [0, 0, 0])
    for kind, r in subs:
        for model, v in r["by_model"].items():
            t = tot[(kind, model)]
            t[0] += 1
            t[1] += v["calls"]
            t[2] += v["context_total"]
    return tot


def _k(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1e3 else str(n)


def report(r, subs=()):
    out = [
        f"model calls        {r['calls']}",
        f"context, total     {r['context_total']:,}  ({_k(r['context_total'])})",
        f"context, peak      {r['context_peak']:,}",
        f"context, median    {r['context_median']:,}",
        f"output tokens      {r['output_tokens']:,}",
        f"tool results       {r['tool_result_chars']:,} chars (~{_k(r['tool_result_chars'] // 4)} tokens)",
        "",
    ]
    out += [f"  {m:<16} {v['calls']:>5} calls  {_k(v['context_total'])} context"
            for m, v in sorted(r["by_model"].items())]
    if subs:
        out += ["", "subagents (type, model)   agents  calls  context"]
        out += [f"  {k:<14} {m:<12} {n:>4} {c:>6}  {_k(t)}"
                for (k, m), (n, c, t) in sorted(_sub_totals(subs).items())]
    if r["batches"]:
        out += ["", f"runner batches, main-session calls: {_batches(r)}"]
    out += ["", "per tool           calls      chars"]
    for name, v in sorted(r["per_tool"].items(), key=lambda kv: -kv[1]["chars"]):
        out.append(f"  {name:<16} {v['calls']:>5} {v['chars']:>10,}")
    out += ["", "10 largest tool results (chars, tool, id)"]
    out += [f"  {c:>9,}  {n:<12} {t}" for c, n, t in r["largest_results"]]
    out += ["", f"10 segments by carry (tokens that entered context between two calls, the "
                f"previous output plus the results named, x the calls re-reading them; fixed "
                f"context {r['carry_fixed']:.0%} of the total, segments ending in tool results "
                f"{r['carry_with_results']:.0%})"]
    out += [f"  {_k(k):>7}  {g:>7,} x {n + 1:<4} {lab}" for k, g, n, lab in r["carry_top"]]
    counts = Counter(p for p, _, _ in r["reads"])
    out += ["", f"files Read ({len(r['reads'])} calls)"]
    for path, n in counts.most_common():
        ranged = sum(1 for p, o, l in r["reads"] if p == path and (o or l))
        out.append(f"  {n}x ({ranged} ranged)  {path}")
    if r["bad_lines"]:
        out.append(f"\n{r['bad_lines']} unparseable line(s) skipped")
    return "\n".join(out)


def row(r, unit, pr, date, subs=()):
    """One `docs/cost_log.md` table row; subagent totals and runner batches as
    suffixes on the unit."""
    if subs:
        unit += " · subagents: " + ", ".join(
            f"{k} {m} {_k(t)}" for (k, m), (_, _, t) in sorted(_sub_totals(subs).items()))
    if r["batches"]:
        unit += " · runner batches, main calls: " + _batches(r)
    return (f"| {date} | {unit} | {r['calls']} | {_k(r['context_peak'])} "
            f"| {_k(r['context_total'])} | {_k(r['tool_result_chars'] // 4)} | {pr} |")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("transcript", type=Path)
    ap.add_argument("--row", metavar="UNIT", help="print a cost_log.md row for this unit")
    ap.add_argument("--pr", default="—")
    ap.add_argument("--date", default=None, help="default: today")
    ap.add_argument("--task", action="append", default=[], metavar="ID",
                    help="print the main-session calls in this task's window (repeatable)")
    a = ap.parse_args(argv)
    if not a.transcript.is_file():
        sys.exit(f"no such transcript: {a.transcript}")
    with a.transcript.open(encoding="utf-8") as f:
        r = analyse(f)
    if r["calls"] == 0:
        sys.exit(f"{a.transcript}: no assistant usage records; not a transcript?")
    subs = subagents(a.transcript)
    if a.task:
        for task in a.task:
            w = r["tasks"].get(task)
            print(f"{task}: " + (f"{w['main_calls']}{' open' if w['open'] else ''} main calls "
                                 f"({w['kind']})" if w else "no launch found"))
    elif a.row:
        import datetime
        print(row(r, a.row, a.pr, a.date or datetime.date.today().isoformat(), subs))
    else:
        print(report(r, subs))


if __name__ == "__main__":
    main()
