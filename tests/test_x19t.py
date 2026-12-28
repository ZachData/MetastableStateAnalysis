"""`trackC_writeup/x19t.py`: the frozen words and guards (design-X19t.md), and the data arms' transforms."""
import json

import numpy as np
import pytest

from trackC_writeup import x19t as t

pytestmark = pytest.mark.pure


def _rec(L, held=(5.3, 5.0), growth=3.0):
    """A run record whose last layer's E2 is L and whose OV norms grew ``growth`` times."""
    pt = lambda step, e2, loss, n: {"step": step, "e2": [[e2] * 4], "norm": [[n] * 4], "held_loss": loss,  # noqa: E731
                                    "copy_last": [-0.1] * 4}
    return {"points": [pt(0, 0.5, 9.0, 1.0), pt(384, L, held[0], growth), pt(768, L, held[1], growth)]}


def _arms(**over):
    recs = {a: [_rec(0.1) for _ in t.SEEDS] for a in t.SCORED}
    recs.update(over)
    return t.read_arms(recs)


def test_words_need_all_four_seeds():
    assert t.word([0.1, 0.2, 0.25, 0.05]) == "kept"
    assert t.word([0.35, 0.5, 0.4, 0.6]) == "gone"
    assert t.word([0.1, 0.1, 0.1, 0.5]) == "between"
    assert t.word([0.1, 0.1]) == "incomplete"


def test_slow_arm_is_not_called_gone():
    out = _arms(B0=[_rec(0.5, held=(6.0, 5.5)) for _ in t.SEEDS], WD0=[_rec(0.5) for _ in t.SEEDS])
    assert out["arms"]["B0"]["word"] == "gone-or-slower"     # 5.5 is above H8's 5.3 at 384
    assert out["arms"]["WD0"]["word"] == "gone"


def test_data_arm_with_idle_heads_says_so():
    out = _arms(IID=[_rec(0.5, growth=1.1) for _ in t.SEEDS], SHUF=[_rec(0.5) for _ in t.SEEDS])
    assert out["arms"]["IID"]["word"] == "gone, heads idle"
    assert out["arms"]["SHUF"]["word"] == "gone"
    assert out["gate"]["h8_kept"]


def test_bigram_stream_only_uses_observed_successors():
    rng = np.random.default_rng(0)
    stream = rng.integers(0, 20, 5000).astype(np.uint16)
    out = t.bigram_stream(stream, 400, 4, seed=1, v=20)
    seen = set(zip(stream[:-1].tolist(), stream[1:].tolist()))
    assert all((int(a), int(b)) in seen for row in out for a, b in zip(row[:-1], row[1:]))


def test_remap_keeps_the_most_frequent_and_drops_the_rest():
    rows = np.array([[7, 7, 7, 3, 3, 9], [7, 3, 9, 9, 9, 1]], dtype=np.uint16)
    stream, row_end, top = t.remap(rows, v=2)
    assert list(top) == [7, 9] or list(top) == [9, 7]
    assert len(stream) == int(np.isin(rows, top).sum()) and row_end[-1] == len(stream)


def test_read_writes_its_reading_from_records_on_disk(tmp_path, monkeypatch):
    """The reader's own record must be writable (a writer that refuses after the runs would cost the unit)."""
    monkeypatch.setattr(t, "plant", lambda: {"L": {"init": [0.5]}, "words": {"init": "gone"}, "pass": True})
    rng = np.random.default_rng(0)
    for arm in t.SCORED:
        for seed in t.SEEDS:
            rec = _rec(float(rng.uniform(0.05, 0.2)), held=(5.3, float(rng.uniform(4.9, 5.1))))
            rec.update({"done": True, "cfg": t.cfg(arm), "seed": seed, "code": "c",
                        "prep": {"stream_sha256": "s", "bigram_sha256": "b"}})
            (tmp_path / f"{arm}_s{seed}").mkdir()
            (tmp_path / f"{arm}_s{seed}" / "record.json").write_text(json.dumps(rec))
    res = t.read(tmp_path)
    assert (tmp_path / "reading.json").exists() and res["arms"]["H8"]["word"] == "kept" and res["gate"]["h8_kept"]


def test_a_done_run_from_other_code_is_refused(tmp_path):
    """PR #496's review, finding 4: a finished record was skipped whatever had made it."""
    from core.record_load import RecordStale
    (tmp_path / "prep.json").write_text("{}")
    run = tmp_path / "H8_s1"
    run.mkdir()
    (run / "record.json").write_text(json.dumps({"done": True, "code": "000000000000", "cfg": t.cfg("H8"),
                                                 "steps": 768, "prep": {}}))
    with pytest.raises(RecordStale, match="code"):
        t.train("H8", 1, tmp_path, 768, 1, root=tmp_path)


def test_no_arm_is_scored_when_h8_does_not_replicate():
    out = _arms(H8=[_rec(0.5) for _ in t.SEEDS], IID=[_rec(0.5) for _ in t.SEEDS])
    assert not out["gate"]["h8_kept"] and out["arms"]["H8"]["word"] == "gone"
    assert {a["word"] for k, a in out["arms"].items() if k != "H8"} == {"unread: H8 did not replicate"}


def test_bigram_chain_survives_a_token_seen_only_at_the_end():
    got = t.bigram_stream(np.array([0, 1], np.uint16), n=40, chains=4, seed=1, v=3)
    assert set(np.unique(got)) <= {0, 1}
