"""tools/ts_q9_qk.py: the QK rescaling leaves the function unchanged, the words, and the reader on synthetic records."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.deps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import ts_q9_qk as k  # noqa: E402

torch = pytest.importorskip("torch")


def test_the_qk_rescaling_leaves_the_function_and_is_undone_after_a_run():
    base = k.q9.init
    seen = {}

    def peek(seed, alpha, opt, lr, max_steps):
        seen["p"] = k.q9.init(seed, alpha)
        return {"curve": [], "onset": None, "seconds": 0.0}

    real = k.q9.train
    k.q9.train = peek
    try:
        k.train(0, 1.0, 4.0, "sgd", 0.1)
    finally:
        k.q9.train = real
    assert k.q9.init is base
    ids = k.q9.batch(np.random.default_rng(0), 4)
    with torch.no_grad():
        a, _ = k.q9.forward(base(0, 1.0), ids)
        b, _ = k.q9.forward(seen["p"], ids)
    assert torch.allclose(a, b, atol=1e-5)
    assert torch.linalg.norm(seen["p"]["Q0"]) > 10 * torch.linalg.norm(seen["p"]["K0"])


def test_split_words():
    assert k.split_word([1, 2], [3, 4]) == "QK's parametrisation moves onset more"
    assert k.split_word([5, 6], [3, 4]) == "QK's parametrisation moves onset less"
    assert k.split_word([2, 6], [3, 4]) == "not separated"


def test_read_writes_from_synthetic_records_including_a_run_that_never_formed(tmp_path, monkeypatch):
    curve = [{"step": 100, "delta_ov": 0.01, "delta_qk": 0.2}]
    for name, *_ in k.conditions():
        never = name.startswith("sgd|qk4.0")
        (tmp_path / (name.replace("|", "_") + ".json")).write_text(json.dumps(
            {"code": k.code_sha(), "onset": None if never else 100, "curve": curve}))
    monkeypatch.setattr(k, "base_record", lambda name: {"onset": 200 + 25 * int(name[-1])})
    res = k.read(tmp_path)
    never, early = res["opt"]["sgd"]["qk4.0"], res["opt"]["sgd"]["qk0.25"]
    assert (never["word"], never["delta_at_onset"], never["gradient_flow"]) == ("slower", None, False)
    assert (early["word"], early["gradient_flow"]) == ("faster", False)        # δ 0.2 is above the gate
    assert res["opt"]["adam"]["qk0.25"]["gradient_flow"] is True               # the gate is SGD's only
    assert res["opt"]["sgd"]["split4.0"] == "QK's parametrisation moves onset less"
    assert (tmp_path / "reading.json").exists()


def test_the_known_answer_writes_when_the_two_onsets_agree(tmp_path, monkeypatch):
    """Equal onsets are the passing case, and the writer refuses a constant field unless told why."""
    monkeypatch.setattr(k, "base_record", lambda name: {"onset": 3925})
    monkeypatch.setattr(k, "train", lambda *a: {"onset": 3925})
    assert k.known_answer(tmp_path)["pass"]
    monkeypatch.setattr(k, "train", lambda *a: {"onset": 5000})
    (tmp_path / "known.json").unlink()
    with pytest.raises(k.QKError, match="known answer"):
        k.known_answer(tmp_path)


@pytest.mark.parametrize("onset", [5000, None])               # None: no onset formed by the cap
def test_a_failed_known_answer_is_not_passed_over_the_second_time(tmp_path, monkeypatch, onset):
    monkeypatch.setattr(k, "base_record", lambda name: {"onset": 3925})
    runs = []
    monkeypatch.setattr(k, "train", lambda *a: runs.append(a) or {"onset": onset})
    for _ in range(2):
        with pytest.raises(k.QKError, match="known answer"):
            k.known_answer(tmp_path)
    assert len(runs) == 1
