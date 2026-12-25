"""X19d at 160m: the schedule, the reading rule, its planted gates and the sham's projection (CPU)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("torch")
import torch  # noqa: E402

from trackC_writeup import x19d160 as x  # noqa: E402

pytestmark = pytest.mark.deps
SEEDS = [3.00, 3.01, 3.02, 2.99, 3.005, 3.015, 2.995, 3.01, 3.0, 3.008]      # range 0.03


def test_the_schedule_is_160ms():
    assert x.lr160(0) == 0 and x.lr160(1430) == pytest.approx(6e-4)
    assert x.lr160(143000) == pytest.approx(6e-5)
    assert len(x.SAVE_STEPS) == 26 and x.SAVE_STEPS[-1] == 2000


def test_every_reading_is_reachable():
    r = lambda pi, pir: x.r1(3.0, pi, pir, 3.0, SEEDS)["label"]               # noqa: E731
    assert r(3.02, 3.02) == "no cost larger than the bar"
    assert r(3.20, 3.01) == "costs, and more than the rotated constraint"
    assert r(3.20, 3.19) == "costs, as a constraint of that size does"
    assert r(3.05, 3.025) == "costs, not separated from the sham"
    assert r(3.05, 3.20) == "sham harder: no reading"
    assert x.r1(3.2, 3.3, 3.3, 3.0, SEEDS)["bar"] == pytest.approx(0.2)       # a harness gap widens the bar
    assert [x.onset_word(a, 1000) for a in (1000, 1250, 768, None)] == ["same step", "later", "earlier",
                                                                        "not formed by 2000"]


def test_the_planted_gates():
    assert x.loader_null(3.0001, 3.0)["pass"]
    assert not x.loader_null(3.01, 3.0)["pass"]                               # another row set or precision
    assert x.effect_gate(3.5, 3.4, 3.0, SEEDS)["pass"]
    assert not x.effect_gate(3.01, 3.4, 3.0, SEEDS)["pass"]


def test_the_sham_projects_the_rotated_core_and_the_rotations_have_det_one():
    rng = np.random.default_rng(0)
    for n in (6, 64):
        assert np.linalg.det(x.draw_rotation(rng, n)) == pytest.approx(1.0)

    d, H, dh = 24, 3, 8

    class Attn:
        def __init__(self):
            self.num_attention_heads = H
            self.query_key_value = torch.nn.Linear(d, 3 * H * dh, bias=False).double()
            self.dense = torch.nn.Linear(H * dh, d, bias=False).double()

    class Layer:
        def __init__(self):
            self.attention = Attn()

    class Model:
        def __init__(self):
            self.gpt_neox = type("G", (), {"layers": [Layer()]})()

    torch.manual_seed(0)
    m = Model()
    R = [torch.from_numpy(np.stack([x.draw_rotation(np.random.default_rng([1, h]), dh) for h in range(H)]))]
    before = x.x19d.cores(m.gpt_neox.layers[0])[2].clone()
    info = x.project_rotated(m, R)
    after = x.x19d.cores(m.gpt_neox.layers[0])[2]
    M = R[0] @ after
    assert torch.linalg.eigvalsh((M + M.mT) / 2).min() > -1e-8
    assert info["removed_med"] > 0
    assert torch.allclose(after - before, R[0].mT @ x._negative_part(R[0] @ before), atol=1e-10)
    assert x.removal(m, R) < 1e-8


def test_a_record_from_another_step_function_is_refused():
    x.require_same_code({"code": x.CODE, "deps": x.DEPS}, "here")
    for rec in ({"code": x.CODE}, {"code": x.CODE, "deps": {**x.DEPS, "c4_train": "0" * 12}},
                {"code": "0" * 12, "deps": x.DEPS}):
        with pytest.raises(x.X19d160Refused):
            x.require_same_code(rec, "there")


def test_the_held_loss_is_c4s_mean_at_any_batch(monkeypatch):
    import torch

    class Fake:
        def __call__(self, input_ids):
            g = torch.Generator().manual_seed(0)
            table = torch.randn(32, 32, generator=g)
            return type("O", (), {"logits": table[input_ids]})

    rows = np.random.default_rng(0).integers(0, 32, (6, 9))
    monkeypatch.setattr(x.ct, "HELD_OUT", (0, 6))
    want = x.ct.held_loss(Fake(), rows, "cpu")
    for b in (1, 2, 4):
        assert x.held_loss(Fake(), rows, "cpu", b) == pytest.approx(want, rel=1e-6)


def _synthetic_run(root, monkeypatch, done=("A0", "Pi", "PiR"), refused=(), pi=3.2, pir=3.19):
    """Records shaped as the chain writes them, enough for `read`."""
    import json
    monkeypatch.setattr(x, "ROOT", root)
    stamp = {"code": x.CODE, "deps": x.DEPS}
    seeds = {f"{s}.{k}": v for s in x.CONTROL_STEPS for k, v in enumerate(SEEDS)}
    (root / "controls.json").write_text(json.dumps({**stamp, "seeds": seeds,
                                                    "static": {f"{x.UNTIL}.released": {"held": 3.0}}}))
    for arm, loss in (("A0", 3.0), ("Pi", pi), ("PiR", pir)):
        if arm in refused:
            x.tg.mark_refused(root / arm, first_bad=300, reason="diverged")
            states = {"0": {"ind": 0.0}, "256": {"ind": 0.0}}
        elif arm in done:
            states = {"1000": {"ind": 0.9, "held": 3.0}, "2000": {"ind": 0.9, "held": loss}}
            (root / arm).mkdir()
            (root / arm / "meta.json").write_text(json.dumps(stamp))
            (root / arm / "done.json").write_text("{}")
            (root / arm / "train_log.jsonl").write_text(json.dumps({"shares_at": x.UNTIL, "shares": [0.5]}) + "\n")
        else:
            continue
        (root / f"probe_{arm}.json").write_text(json.dumps({"code": x.CODE, "states": states}))


def _read_label(root, without=()):
    import json
    import types
    x.read(types.SimpleNamespace(without=list(without)))
    return json.loads((root / "reading.json").read_text())


def test_read_with_every_arm(tmp_path, monkeypatch):
    _synthetic_run(tmp_path, monkeypatch)
    out = _read_label(tmp_path)
    assert out["r1"]["label"] == "costs, as a constraint of that size does" and out["lost"] == {}


def test_a_lost_sham_leaves_the_cost_with_no_attribution(tmp_path, monkeypatch):
    for k, kw in enumerate(({"refused": ("PiR",)}, {"done": ("A0", "Pi")})):
        root = tmp_path / str(k)
        root.mkdir()
        _synthetic_run(root, monkeypatch, **kw)
        out = _read_label(root, () if "refused" in kw else ("PiR",))
        assert out["r1"]["label"] == "costs; no sham, so no attribution" and out["r2"]["Pi"] == "same step"


def test_a_lost_pi_gives_no_r1_and_an_unfinished_arm_is_refused(tmp_path, monkeypatch):
    _synthetic_run(tmp_path, monkeypatch, refused=("Pi",))
    out = _read_label(tmp_path)
    assert out["r1"]["label"].startswith("no reading: Pi did not reach") and "d_pir" in out["r1"]
    other = tmp_path / "unfinished"
    other.mkdir()
    _synthetic_run(other, monkeypatch, done=("A0", "Pi"))
    with pytest.raises(x.X19d160Refused):
        _read_label(other)
