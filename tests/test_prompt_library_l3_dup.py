"""prompt_library/l3_dup.py (L′ (b)): the matcher finds planted copies and near copies and not rewritten ones, and
the reading refuses anything short of all thirty shards. Synthetic text only; the library is not read."""
import numpy as np
import pytest

from prompt_library import l3_dup as d

pytestmark = pytest.mark.pure


def _text(seed, n=400):
    rng = np.random.default_rng(seed)
    words = ["".join(chr(97 + c) for c in rng.integers(0, 26, 6)) for _ in range(3000)]
    return " ".join(rng.choice(words, n)) + ' with a "quote", a \\ and a naïve é\n'


def test_planted_copies_are_found_and_rewrites_are_not():
    pytest.importorskip("numba")
    items = {k: _text(i) for i, k in enumerate(("exact", "near", "far", "absent"))}
    stream = [d.line(_text(100 + i)) for i in range(20)]
    stream += [d.line("Before. " + items["exact"] + " After."), d.line(d.swap_words(items["near"], 0.03, 0)),
               d.line(d.swap_words(items["far"], 0.30, 0))]
    m = d.Matcher(items)
    data = b"".join(stream)
    assert m.block(data) == len(stream)
    assert m.best["exact"] == 1.0
    assert m.best["near"] >= d.NEAR
    assert m.best.get("far", 0.0) < d.NEAR
    assert m.best.get("absent", 0.0) < 0.1         # the texts share their closing phrase, nothing else


def test_a_match_split_across_two_reads_is_still_found():
    pytest.importorskip("numba")
    items = {"a": _text(1)}
    data = d.line(_text(2)) + d.line(items["a"])
    chunks = iter([data[:len(data) // 2], data[len(data) // 2:], b""])
    m = d.Matcher(items)
    assert m.stream(lambda _n: next(chunks)) == (2, len(data))
    assert m.best["a"] == 1.0


def _records(n=30, code="c"):
    return [{"shard": f"{i:02d}", "code": code, "n_items": 2, "no_probe": [], "docs": 1, "raw_bytes": 1,
             "items": {"val_0000": {"best": 0.3, "scored": 1, "near": 0, "capped": False}} if i else
             {"test_0001": {"best": 0.7, "scored": 1, "near": 1, "capped": False}}} for i in range(n)]


def test_the_reading_counts_over_all_shards():
    out = d.reading(_records())
    assert out["splits"]["test"]["near"] == ["test_0001"] and out["splits"]["val"]["near"] == []
    assert out["splits"]["val"]["n_ge_0.2"] == 1 and out["docs"] == 30


@pytest.mark.parametrize("records", [_records(29), _records()[:29] + _records(1, code="other")])
def test_a_missing_shard_or_mixed_code_is_refused(records):
    with pytest.raises(SystemExit):
        d.reading(records)
