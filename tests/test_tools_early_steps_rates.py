"""
tests/test_tools_early_steps_rates.py — the early-steps theory and simulator run each Pythia size at that size's
own peak rate (EleutherAI/pythia models/<size>/*.yml). One rate for all sizes put 410m 3.3 x too fast until
2026-12-29, and no calibration against the same simulator could see it (docs/EARLY_STEPS.md §8).
"""
import pytest

pytest.importorskip("torch")

from tools import early_steps_theory as th  # noqa: E402

pytestmark = pytest.mark.pure

PUBLISHED = {"70m": 1e-3, "160m": 6e-4, "410m": 3e-4}


@pytest.mark.parametrize("size,rate", PUBLISHED.items())
def test_each_pythia_size_runs_at_its_published_peak(size, rate):
    assert th.peak(*th.SHAPES[size]) == rate


def test_the_summed_rate_of_checkpoint_k_counts_updates_of_rate_zero_to_k_minus_1():
    d, L = th.SHAPES["410m"]
    assert th.tau(4, d, L) == pytest.approx(3e-4 * (0 + 1 + 2 + 3) / th.WARMUP)


def test_the_160m_training_chain_uses_the_same_peak():
    from trackC_writeup import x19d160

    assert x19d160.PEAK == PUBLISHED["160m"]


def test_v3_freeze_passes_each_shape_to_tau(monkeypatch, capsys):
    import numpy as np

    from tools import early_steps_v3 as v3

    def fake(size, v3_=True):
        L = v3.th.SHAPES[size][1]
        row = {"D": np.ones(L), "cos_top": np.ones(L), "exp_falls": 0.0}
        return [{"rows": {k: row for k in v3.CKS}, "D": np.ones(L)}]

    monkeypatch.setattr(v3, "predictions", fake)
    v3.freeze()
    assert "half by" in capsys.readouterr().out
