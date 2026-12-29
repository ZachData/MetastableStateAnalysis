"""`x19t.train` end to end on a tiny model and a synthetic stream: every checkpoint's record is writable.
Needs the real torch/transformers: ``SMOKE_REAL_DEPS=1 pytest -m smoke``."""
import json

import numpy as np
import pytest

from trackC_writeup import x19t as t

pytestmark = pytest.mark.smoke


def test_train_writes_a_populated_record(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    stream = rng.integers(0, t.V, 6000).astype(np.uint16)
    np.save(tmp_path / "stream.npy", stream)
    np.save(tmp_path / "row_end.npy", np.arange(600, 6001, 600))
    np.save(tmp_path / "bigram.npy", t.bigram_stream(stream, 1024, 4, seed=0))
    (tmp_path / "prep.json").write_text(json.dumps({"tokens": len(stream), "stream_sha256": "x", "bigram_sha256": "y"}))
    monkeypatch.setitem(t.ARMS, "tiny", {"d": 16, "heads": 2, "layers": 2, "mlp": 1, "data": "bigram"})
    monkeypatch.setattr(t, "BATCH", 2)
    monkeypatch.setattr(t, "CHECKPOINTS", (0, 1, 2))
    monkeypatch.setattr(t, "TOP_COPY", 50)
    rec = json.loads(t.train("tiny", 1, tmp_path / "out", 2, 1, tmp_path).read_text())
    assert rec["done"] and [p["step"] for p in rec["points"]] == [0, 1, 2]
    assert len(rec["points"][-1]["e2"]) == 2 and len(rec["points"][-1]["copy_last"]) == 2
