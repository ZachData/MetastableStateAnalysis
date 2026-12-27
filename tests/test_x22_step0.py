"""trackC_writeup/x22_step0.py: the reading's words and counts (no weights, no model)."""
import json

import numpy as np
import pytest

from trackC_writeup import x22_step0 as X

pytestmark = pytest.mark.pure


def test_rank_counts_ties_half():
    ref = np.array([0, 0, 2, 4])
    assert X.rank_in(0, ref) == pytest.approx(0.25)
    assert X.rank_in(2, ref) == pytest.approx(0.625)
    assert X.rank_in(9, ref) == 1.0


def test_words():
    ref = np.arange(101)
    assert X.word([50] * 10, ref) == "as drawn"
    assert X.word([90] * 10, ref) == "more falls than drawn"
    assert X.word([10] * 10, ref) == "fewer falls than drawn"
    assert X.word([50] * 9 + [200], ref) == "more falls than drawn"       # one above the largest draw


def test_planted_null_rarely_leaves_as_drawn():
    ref = np.random.default_rng(1).poisson(3.0, 200)
    assert X.planted_null(ref, n=500) >= 0.95


def test_falls_and_sum():
    one = X.falls([1.0, 0.5, 0.6, 0.599999])
    assert one["v"] == 1 and one["layers"] == [1] and one["v5"] == 1
    both = X.summed({"a": [1.0, 0.5], "b": [1.0, 0.99999]})
    assert both["v"] == 1 and both["v5"] == 1 and both["max_drop"] == pytest.approx(0.5)


def test_law_and_draw_shapes():
    s = X.law_sigmas()
    assert s["qkv"] == pytest.approx(np.sqrt(2 / (5 * 1024))) and s["att_out"] == pytest.approx(2 / (24 * 32))
    assert X.law_sigmas(2.0)["mlp_out"] == pytest.approx(2 * s["mlp_out"])


def test_draws_and_read_write_their_records(tmp_path, monkeypatch):
    """The writer accepts what draws() and read() hand it (two refusals on 12-27 came after the compute)."""
    V1 = ("a", "b")
    flat = [1.0 + 1e-3 * i for i in range(25)]                             # no fall anywhere: the hardest record
    monkeypatch.setattr(X, "OUT", tmp_path)
    monkeypatch.setattr(X, "N_DRAWS", 20)
    monkeypatch.setattr(X, "N_PLANT", 10)
    monkeypatch.setattr(X, "real_records", lambda: {s: {p: {"e1": flat} for p in V1} for s in range(10)})
    monkeypatch.setattr(X, "prompt_rows", lambda recs: ({p: np.arange(4) for p in V1}, list(range(4))))
    monkeypatch.setattr(X, "draw_weights", lambda rng, vocab, out_scale=1.0: None)
    monkeypatch.setattr(X, "states", lambda rows, W: [None] * 25)
    rising = iter(range(10**6))
    monkeypatch.setattr(X, "e1_of", lambda state: 1.0 + 1e-3 * next(rising))
    monkeypatch.setattr(X, "hf_null", lambda vocab, ids, i: {p: [1.0 + 1e-3 * next(rising) for _ in range(25)] for p in V1})
    assert X.draws() == 0
    X.write_record(tmp_path / "gate.json", {"k1_rel_gap": {"a": 0.0}, "k2_sd_over_law": {"embed": 1.0},
                                            "k1_pass": True, "k2_pass": True, "code": X.code_sha()},
                   require=("k1_rel_gap",), allow_constant={"k1_rel_gap": "zero"})
    assert X.read() == 0
    got = json.loads((tmp_path / "reading.json").read_text())
    assert got["word"] == "as drawn" and got["mean_rank"] == 0.5
