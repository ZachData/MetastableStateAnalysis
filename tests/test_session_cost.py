"""
tests/test_session_cost.py -- tools/session_cost.py on a synthetic transcript.

The case that matters: one API call is several assistant records sharing a
`message.id`; counting records instead of ids would triple the call count.
"""
import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pure

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import session_cost  # noqa: E402


def _asst(mid, blocks, inp, read, create, out):
    return {"type": "assistant", "message": {
        "id": mid, "role": "assistant", "content": blocks,
        "usage": {"input_tokens": inp, "cache_read_input_tokens": read,
                  "cache_creation_input_tokens": create, "output_tokens": out}}}


def _result(tid, content):
    return {"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": tid, "content": content}]}}


def _lines():
    recs = [
        {"type": "user", "message": {"role": "user", "content": "go"}},
        {"type": "mode", "mode": "normal"},
        # call m1: three records, one usage
        _asst("m1", [{"type": "thinking", "thinking": ""}], 10, 1000, 200, 50),
        _asst("m1", [{"type": "text", "text": "hi"}], 10, 1000, 200, 50),
        _asst("m1", [{"type": "tool_use", "id": "t1", "name": "Read",
                      "input": {"file_path": "/a.md", "offset": 5, "limit": 10}}],
              10, 1000, 200, 50),
        _result("t1", "x" * 300),
        # call m2: two tool uses
        _asst("m2", [{"type": "tool_use", "id": "t2", "name": "Bash", "input": {"command": "ls"}},
                     {"type": "tool_use", "id": "t3", "name": "Read",
                      "input": {"file_path": "/a.md"}}], 5, 2000, 100, 70),
        _result("t2", [{"type": "text", "text": "y" * 40}, {"type": "text", "text": "z" * 60}]),
        _result("t3", "w" * 500),
        # call m3: the peak
        _asst("m3", [{"type": "text", "text": "done"}], 1, 5000, 0, 20),
    ]
    return [json.dumps(r) for r in recs] + ["", "{not json"]


def test_calls_are_distinct_message_ids():
    r = session_cost.analyse(_lines())
    assert r["calls"] == 3


def test_context_total_peak_output():
    r = session_cost.analyse(_lines())
    assert r["context_total"] == 1210 + 2105 + 5001
    assert r["context_peak"] == 5001
    assert r["output_tokens"] == 50 + 70 + 20


def test_tool_results_attributed_and_ranked():
    r = session_cost.analyse(_lines())
    assert r["per_tool"] == {"Read": {"calls": 2, "chars": 800},
                             "Bash": {"calls": 1, "chars": 100}}
    assert r["tool_result_chars"] == 900
    assert [x[2] for x in r["largest_results"]] == ["t3", "t1", "t2"]


def test_reads_and_bad_lines():
    r = session_cost.analyse(_lines())
    assert r["reads"] == [("/a.md", 5, 10), ("/a.md", None, None)]
    assert r["bad_lines"] == 1
    assert "2x (1 ranged)  /a.md" in session_cost.report(r)


def test_row_and_cli(tmp_path, capsys):
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(_lines()))
    session_cost.main([str(p), "--row", "unit", "--pr", "#1", "--date", "2026-01-01"])
    assert capsys.readouterr().out.strip() == "| 2026-01-01 | unit | 3 | 5k | 8k | 225 | #1 |"


def test_refuses_file_without_usage(tmp_path):
    p = tmp_path / "empty.jsonl"
    p.write_text(json.dumps({"type": "user", "message": {"content": "x"}}) + "\n")
    with pytest.raises(SystemExit):
        session_cost.main([str(p)])


def test_by_model_splits_calls_and_context():
    recs = [_asst("a", [], 1, 100, 0, 1), _asst("b", [], 1, 200, 0, 1)]
    recs[0]["message"]["model"] = "claude-opus-5-5"
    recs[1]["message"]["model"] = "claude-haiku-4-5-20251001"
    r = session_cost.analyse(json.dumps(x) for x in recs)
    assert r["by_model"] == {"opus-5-5": {"calls": 1, "context_total": 101},
                             "haiku-4-5": {"calls": 1, "context_total": 201}}


def test_subagents_followed_and_suffixed_on_the_row(tmp_path, capsys):
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(_lines()))
    sub = tmp_path / "s" / "subagents"
    sub.mkdir(parents=True)
    rec = _asst("h1", [], 0, 3000, 0, 5)
    rec["message"]["model"] = "claude-haiku-4-5-20251001"
    (sub / "agent-x.jsonl").write_text(json.dumps(rec))
    (sub / "agent-x.meta.json").write_text(json.dumps({"agentType": "runner"}))
    session_cost.main([str(p), "--row", "unit", "--pr", "#1", "--date", "2026-01-01"])
    # main-session columns unchanged; the subagent's total rides on the unit cell
    assert capsys.readouterr().out.strip() == (
        "| 2026-01-01 | unit · subagents: runner haiku-4-5 3k | 3 | 5k | 8k | 225 | #1 |")
    session_cost.main([str(p)])
    assert "runner         haiku-4-5       1      1  3k" in capsys.readouterr().out


def _launch(mid, tid, aid, status="async_launched", model="claude-haiku-4-5-20251001"):
    use = _asst(mid, [{"type": "tool_use", "id": tid, "name": "Agent",
                       "input": {"subagent_type": "runner", "prompt": "run it"}}], 0, 100, 0, 1)
    res = _result(tid, "launched")
    res["toolUseResult"] = {"agentId": aid, "resolvedModel": model}
    if status:
        res["toolUseResult"]["status"] = status
    return [use, res]


def _notify(aid):
    return {"type": "user", "message": {"role": "user", "content":
            f"<task-notification>\n<task-id>{aid}</task-id>\n<status>completed</status>"}}


def _batch(r):
    return [(b["main_calls"], b["model"], b["open"]) for b in r["batches"]]


def test_runner_batch_counts_launch_through_the_reading_call():
    recs = [_asst("m0", [], 0, 100, 0, 1),                  # before: not counted
            *_launch("m1", "t1", "a1"),                     # 1: the launch
            _asst("m2", [], 0, 100, 0, 1),                  # 2: other work meanwhile
            _notify("a1"),
            _asst("m3", [], 0, 100, 0, 1),                  # 3: reads the report
            _asst("m4", [], 0, 100, 0, 1)]                  # after: not counted
    r = session_cost.analyse(json.dumps(x) for x in recs)
    assert _batch(r) == [(3, "haiku-4-5", False)]


def test_runner_batch_open_and_other_agents_ignored():
    other = _asst("m0", [{"type": "tool_use", "id": "t0", "name": "Agent",
                          "input": {"subagent_type": "Explore", "prompt": "x"}}], 0, 100, 0, 1)
    recs = [other, *_launch("m1", "t1", "a1"), _asst("m2", [], 0, 100, 0, 1),
            _notify("zz")]                                   # someone else's notification
    r = session_cost.analyse(json.dumps(x) for x in recs)
    assert _batch(r) == [(2, "haiku-4-5", True)]


def test_runner_batch_foreground_and_last_notification_wins():
    fg = _launch("m1", "t1", "a1", status="completed")       # report in the tool result
    recs = [*fg, _asst("m2", [], 0, 100, 0, 1), _asst("m3", [], 0, 100, 0, 1),
            *_launch("m4", "t2", "a2"), _notify("a2"), _asst("m5", [], 0, 100, 0, 1),
            _notify("a2"), _asst("m6", [], 0, 100, 0, 1)]   # resumed, notified again
    r = session_cost.analyse(json.dumps(x) for x in recs)
    assert _batch(r) == [(2, "haiku-4-5", False), (3, "haiku-4-5", False)]


def test_runner_batches_suffixed_on_the_row():
    recs = [*_launch("m1", "t1", "a1"), _notify("a1"), _asst("m2", [], 0, 100, 0, 1)]
    r = session_cost.analyse(json.dumps(x) for x in recs)
    assert session_cost.row(r, "unit", "#1", "2026-01-01").startswith(
        "| 2026-01-01 | unit · runner batches, main calls: 2 (haiku-4-5) |")
    assert "runner batches, main-session calls: 2 (haiku-4-5)" in session_cost.report(r)


def _queued(aid):
    """The shape a notification takes when it arrives mid-turn."""
    return {"type": "attachment", "attachment": {
        "type": "queued_command", "commandMode": "task-notification",
        "prompt": f"<task-notification>\n<task-id>{aid}</task-id>\n<status>completed</status>"}}


def test_runner_batch_ends_at_a_mid_turn_notification():
    recs = [*_launch("m1", "t1", "a1"), _asst("m2", [], 0, 100, 0, 1), _queued("a1"),
            _asst("m3", [], 0, 100, 0, 1), _asst("m4", [], 0, 100, 0, 1)]
    r = session_cost.analyse(json.dumps(x) for x in recs)
    assert _batch(r) == [(3, "haiku-4-5", False)]


def test_runner_launch_without_status_is_open_not_foreground():
    recs = [*_launch("m1", "t1", "a1", status=None), _asst("m2", [], 0, 100, 0, 1),
            _asst("m3", [], 0, 100, 0, 1)]
    r = session_cost.analyse(json.dumps(x) for x in recs)
    assert _batch(r) == [(3, "haiku-4-5", True)]


def test_escalation_launched_by_the_reading_call_is_one_batch():
    recs = [*_launch("m1", "t1", "a1"), _notify("a1"),
            *_launch("m2", "t2", "a2", model="claude-sonnet-5"),   # reads Haiku, launches Sonnet
            _asst("m3", [], 0, 100, 0, 1), _notify("a2"),
            _asst("m4", [], 0, 100, 0, 1), _asst("m5", [], 0, 100, 0, 1)]
    r = session_cost.analyse(json.dumps(x) for x in recs)
    assert _batch(r) == [(4, "haiku-4-5>sonnet-5", False)]


def test_monitor_window_by_task_id_skips_the_expiry(tmp_path, capsys):
    use = _asst("m1", [{"type": "tool_use", "id": "t1", "name": "Monitor",
                        "input": {"command": "tail -f log"}}], 0, 100, 0, 1)
    res = _result("t1", "armed")
    res["toolUseResult"] = {"taskId": "b1", "timeoutMs": 1800000}
    event = {"type": "user", "message": {"role": "user", "content":
             "<task-notification>\n<task-id>b1</task-id>\n<event>step 1 done</event>"}}
    expiry = {"type": "user", "message": {"role": "user", "content":
              "<task-notification>\n<task-id>b1</task-id>\n"
              "<event>[Monitor expired after 30m with 2 events delivered.]</event>"}}
    recs = [use, res, _asst("m2", [], 0, 100, 0, 1), event, _queued("b1"),
            _asst("m3", [], 0, 100, 0, 1), _asst("m4", [], 0, 100, 0, 1), expiry,
            _asst("m5", [], 0, 100, 0, 1)]
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in recs))
    session_cost.main([str(p), "--task", "b1", "--task", "nope"])
    assert capsys.readouterr().out.splitlines() == [
        "b1: 3 main calls (Monitor)", "nope: no launch found"]
    r = session_cost.analyse(json.dumps(x) for x in recs)
    assert r["batches"] == []                   # a Monitor is not a runner batch



def _growing():
    """Context grows by exactly each call's cache_creation + input: 1000 fixed, then +3000
    (a big early Bash result), +100 (a small Read), then a compaction drops it to 500."""
    recs = [
        _asst("c1", [{"type": "tool_use", "id": "b", "name": "Bash",
                      "input": {"command": "cat big", "description": "Print the big file"}}],
              0, 0, 1000, 5),
        _result("b", "x" * 12000),
        _asst("c2", [{"type": "tool_use", "id": "r", "name": "Read",
                      "input": {"file_path": "/s.md"}}], 0, 1000, 3000, 5),
        _result("r", "y" * 400),
        _asst("c3", [{"type": "text", "text": "ok"}], 0, 4000, 100, 5),
        _asst("c4", [{"type": "text", "text": "after"}], 0, 0, 500, 5),
    ]
    return [json.dumps(x) for x in recs]


def test_carry_in_tokens_sums_to_the_context_total_and_ranks_the_early_result():
    """#415 review: carry is measured from per-call growth, not characters / 4."""
    r = session_cost.analyse(_growing())
    top = {lab: (k, g, n) for k, g, n, lab in r["carry_top"]}
    assert top["Bash: Print the big file"] == (3000 * 2, 3000, 1)     # c2 and c3 re-read it
    assert top["Read: /s.md"] == (100, 100, 0)
    assert top["fixed context (system, tools, CLAUDE.md, memory, start hook)"][0] == 1000 * 3
    assert top["context after a compaction or clear"] == (500, 500, 0)
    assert sum(k for k, *_ in r["carry_top"]) == r["context_total"]   # 1000+4000+4100+500
    assert r["carry_fixed"] == pytest.approx(3000 / 9600)
    assert "segments by carry" in session_cost.report(r)


def test_carry_run_ends_at_a_shrink():
    r = session_cost.analyse(_growing())
    k, g, n, _ = next(x for x in r["carry_top"] if x[3].startswith("Bash"))
    assert n == 1          # c3 only; c4 comes after the context shrank


def test_carry_growth_is_the_context_difference_not_cache_creation():
    """CodeRabbit on #416: an expired cache re-writes the prefix, so cache_creation (11000) is not
    what entered (1000)."""
    recs = [_asst("e1", [{"type": "text", "text": "a"}], 0, 0, 10000, 1),
            _asst("e2", [{"type": "text", "text": "b"}], 0, 0, 11000, 1)]
    r = session_cost.analyse([json.dumps(x) for x in recs])
    growth = sorted(g for _, g, _, _ in r["carry_top"])
    assert growth == [1000, 10000]
