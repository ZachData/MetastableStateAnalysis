"""tools/early_steps_real.py's amended rules (docs/EARLY_STEPS.md §8): each can fail, and says when it cannot."""
import numpy as np
import pytest

from tools import early_steps_real as real

pytestmark = pytest.mark.pure


def test_r3_says_so_when_unchanged_token_parts_would_pass_it(monkeypatch):
    monkeypatch.setattr(real, "SCALE", 0.77)
    monkeypatch.setattr(real, "COS", 0.85)
    assert real.judge_parts(0.766, 0.849) is True
    assert real.judge_parts(1.0, 1.0) is False
    assert real.judge_parts(0.77, 0.0) is False
    monkeypatch.setattr(real, "SCALE", 0.94)
    monkeypatch.setattr(real, "COS", 0.96)
    assert real.judge_parts(0.94, 0.96) is None
    assert real.judge_parts(0.94, 0.001) is False


def test_a_simulation_at_another_rate_is_refused(tmp_path):
    record = tmp_path / "410m_full_s0_z1.0.json"
    for text in ('{"peak_lr": 0.001}', "{}"):
        record.write_text(text)
        with pytest.raises(SystemExit):
            real.sim.at_current_rate(record, "410m")
    record.write_text('{"peak_lr": 0.0003}')
    assert real.sim.at_current_rate(record, "410m")


def test_r5f_is_not_testable_where_the_count_barely_moved():
    assert real.judge_falls(0, 1, 0) is None
    assert real.judge_falls(0, 5, 1) is True
    assert real.judge_falls(0, 5, 4) is False


def test_the_swaps_return_the_state_itself_when_the_token_parts_are_its_own():
    rng = np.random.default_rng(0)
    X = [rng.normal(size=(8, 5)) + 3 for _ in range(3)]
    same = lambda y: y                                                    # noqa: E731
    for scaled in (True, False):
        assert real.with_mean(X, X, same, scaled) == pytest.approx([real.sim.e1(x) for x in X])
    scale, cos = real.token_parts([2 * x for x in X], X)
    assert scale == pytest.approx([2, 2, 2]) and cos == pytest.approx([1, 1, 1])


def test_rise_rmse_reads_changes_between_states_not_levels():
    E = np.arange(12, dtype=float).reshape(3, 4) ** 2
    assert real.rise_rmse(E + 5.0, E) == pytest.approx(0.0)
    assert real.rise_rmse(E * 2.0, E) > 0
